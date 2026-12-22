"""Networks, itinerary choice and road and site assignment for a given permission."""

from __future__ import annotations

import itertools
import re
import time
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import csr_matrix, vstack

BASE = Path(__file__).resolve().parents[1]


@dataclass
class Network:
    name: str
    nodes: list
    edges: list
    capacity: np.ndarray
    free_time: np.ndarray
    xy: dict
    od: list
    demand: np.ndarray


def load_sioux():
    """Read the TNTP network, coordinates and positive interzonal demand."""
    folder = BASE / "inputs" / "sioux"
    rows = []
    for line in (folder / "SiouxFalls_net.tntp").read_text(encoding="utf8").splitlines():
        fields = line.strip().rstrip(";").split()
        if fields and fields[0].isdigit() and len(fields) >= 10:
            rows.append([float(x) for x in fields[:10]])
    a = np.array(rows)
    xy = {}
    for line in (folder / "SiouxFalls_node.tntp").read_text(encoding="utf8").splitlines():
        fields = line.replace(";", " ").split()
        if fields and fields[0].isdigit():
            xy[int(fields[0])] = np.array([float(fields[1]), float(fields[2])])
    coords = np.array(list(xy.values()))
    span = np.max(np.ptp(coords, axis=0))
    xy = {n: (z - coords.min(axis=0)) / span * 12 for n, z in xy.items()}
    trips = (folder / "SiouxFalls_trips.tntp").read_text(encoding="utf8")
    od, demand = [], []
    for origin, block in re.findall(r"Origin\s+(\d+)(.*?)(?=Origin|\Z)", trips, re.S):
        for dest, amount in re.findall(r"(\d+)\s*:\s*([\d.]+)", block):
            if int(origin) != int(dest) and float(amount) > 0:
                od.append((int(origin), int(dest)))
                demand.append(float(amount) / 10)
    return Network(
        "Sioux Falls",
        sorted(xy),
        [(int(r[0]), int(r[1])) for r in rows],
        a[:, 2] / 10,
        a[:, 4],
        xy,
        od,
        np.array(demand),
    )


def load_grid(n=5):
    """Construct a directed square grid with 2 km spacing."""
    xy = {i * n + j: np.array([float(j) * 2, float(i) * 2]) for i in range(n) for j in range(n)}
    edges = []
    for u in xy:
        i, j = divmod(u, n)
        for di, dj in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            if 0 <= i + di < n and 0 <= j + dj < n:
                edges.append((u, (i + di) * n + j + dj))
    od = [(u, v) for u in xy for v in xy if u != v]
    raw = np.array(
        [
            1 + 3 * (v // n == n // 2 and v % n == n // 2) + 0.5 * np.linalg.norm(xy[u] - xy[v])
            for u, v in od
        ]
    )
    demand = raw / raw.sum() * 18000
    cap = np.array(
        [
            1800
            if (u // n == n // 2 and v // n == n // 2) or (u % n == n // 2 and v % n == n // 2)
            else 1200
            for u, v in edges
        ]
    )
    return Network("Grid", sorted(xy), edges, cap, np.full(len(edges), 3.0), xy, od, demand)


def pick_sites(net, count):
    nodes = net.nodes
    importance = {n: 0.0 for n in nodes}
    for (u, v), d in zip(net.od, net.demand):
        importance[u] += d
        importance[v] += d
    centre = sum(importance[n] * net.xy[n] for n in nodes) / sum(importance.values())
    first = min(nodes, key=lambda n: np.linalg.norm(net.xy[n] - centre))
    selected = [first]
    while len(selected) < count:
        selected.append(
            max(
                (n for n in nodes if n not in selected),
                key=lambda n: min(np.linalg.norm(net.xy[n] - net.xy[s]) for s in selected)
                * (0.65 + 0.35 * importance[n] / max(importance.values())),
            )
        )
    return selected


class Assignment:
    def __init__(
        self,
        net,
        sites,
        ground_k=3,
        air_k=3,
        cruise_kmh=120,
        overhead_min=4,
        air_catalogue=None,
        min_flight_km=2,
    ):
        self.net, self.sites = net, list(sites)
        self.ground_k, self.air_k = ground_k, air_k
        graph = nx.DiGraph()
        edge_index = {edge: i for i, edge in enumerate(net.edges)}
        for (u, v), t in zip(net.edges, net.free_time):
            graph.add_edge(u, v, weight=float(t))
        shortest = dict(nx.all_pairs_dijkstra_path(graph, weight="weight"))
        length = dict(nx.all_pairs_dijkstra_path_length(graph, weight="weight"))
        site_index = {s: i for i, s in enumerate(sites)}
        self.offsets = []
        r_edges, r_sites, constants, is_air, od_idx = [], [], [], [], []
        self.route_paths = []
        self.air_dist = []
        for g, (o, d) in enumerate(net.od):
            start = len(constants)
            for path in itertools.islice(
                nx.shortest_simple_paths(graph, o, d, weight="weight"), ground_k
            ):
                indices = [edge_index[e] for e in zip(path[:-1], path[1:])]
                r_edges.append(indices)
                r_sites.append([])
                constants.append(0.0)
                is_air.append(False)
                od_idx.append(g)
                self.route_paths.append((path, None, None))
                self.air_dist.append(0.0)
            choices = []
            for s in sites:
                for t in sites:
                    if air_catalogue is not None and (s, t) not in air_catalogue[g]:
                        continue
                    distance = np.linalg.norm(net.xy[s] - net.xy[t])
                    if s == t or distance < min_flight_km:
                        continue
                    air_time = overhead_min + distance / cruise_kmh * 60
                    score = length[o][s] + air_time + length[t][d]
                    choices.append((score, s, t, air_time, distance))
            retained = sorted(choices) if air_catalogue is not None else sorted(choices)[:air_k]
            for _, s, t, air_time, distance in retained:
                first, last = shortest[o][s], shortest[t][d]
                indices = [edge_index[e] for p in (first, last) for e in zip(p[:-1], p[1:])]
                r_edges.append(indices)
                r_sites.append([site_index[s], site_index[t]])
                constants.append(air_time)
                is_air.append(True)
                od_idx.append(g)
                self.route_paths.append((first, (s, t), last))
                self.air_dist.append(distance)
            self.offsets.append((start, len(constants)))
        E, S, R = len(net.edges), len(sites), len(constants)
        ar, ac, av, br, bc = [], [], [], [], []
        for r, edges in enumerate(r_edges):
            for e in edges:
                ar.append(e)
                ac.append(r)
                av.append(1.0)
            for s in r_sites[r]:
                br.append(s)
                bc.append(r)
        self.A = csr_matrix((av, (ar, ac)), shape=(E, R))
        self.B = csr_matrix((np.ones(len(br)), (br, bc)), shape=(S, R))
        self.M = vstack([self.A, self.B]).tocsr()
        self.constant = np.array(constants)
        self.is_air = np.array(is_air)
        self.od_idx = np.array(od_idx)
        self.R = R
        self.E = E
        self.S = S
        self.route_ground_indices = [
            np.flatnonzero((self.od_idx == g) & ~self.is_air) for g in range(len(net.od))
        ]
        self.route_all_indices = [np.flatnonzero(self.od_idx == g) for g in range(len(net.od))]
        self.max_routes = max(end - start for start, end in self.offsets)
        self.route_index = np.full((len(net.od), self.max_routes), -1, dtype=int)
        for g, (start, end) in enumerate(self.offsets):
            self.route_index[g, : end - start] = np.arange(start, end)
        self.valid = self.route_index >= 0
        self.idx = np.maximum(self.route_index, 0)
        self.ground_mask = self.valid & ~self.is_air[self.idx]
        self.Ao = np.zeros((E, S))
        for s, idx in site_index.items():
            adjacent = [e for e, (u, v) in enumerate(net.edges) if u == s or v == s]
            for e in adjacent:
                self.Ao[e, idx] = 1 / len(adjacent)
        self.manifest = {
            "network": net.name,
            "nodes": len(net.nodes),
            "links": E,
            "od_pairs": len(net.od),
            "routes": R,
            "sites": sites,
            "ground_k": ground_k,
            "air_k": air_k,
            "cruise_kmh": cruise_kmh,
            "overhead_min": overhead_min,
            "catalogue": "nested_union" if air_catalogue is not None else "top_k",
            "air_routes_per_od": [int(np.sum(self.is_air[a:b])) for a, b in self.offsets],
        }

    def split(self, cost, demand, capable, theta):
        matrix = np.where(self.valid, cost[self.idx], np.inf)
        z = -theta * matrix
        z -= np.max(z, axis=1, keepdims=True)
        z = np.exp(z)
        # Conventional users need their own normalisation. A much cheaper air
        # alternative must never underflow all probabilities in the road set.
        ground_logits = np.where(self.ground_mask, -theta * matrix, -np.inf)
        ground_logits -= np.max(ground_logits, axis=1, keepdims=True)
        ordinary = np.exp(ground_logits)
        ordinary /= ordinary.sum(axis=1, keepdims=True)
        all_prob = z / z.sum(axis=1, keepdims=True)
        conventional = ordinary * demand[:, None] * (1 - capable)
        eligible = all_prob * demand[:, None] * capable
        f = np.zeros(self.R)
        f[self.route_index[self.valid]] = (conventional + eligible)[self.valid]
        ordinary_f = np.zeros(self.R)
        ordinary_f[self.route_index[self.valid]] = conventional[self.valid]
        return f, ordinary_f, ordinary, all_prob

    def solve(
        self,
        demand_scale=1,
        capable=0.1,
        occupation_seconds=0,
        air_capacity=1440,
        road_budget=0.6,
        theta=0.25,
        flight_penalty=5,
        bpr_alpha=0.15,
        bpr_power=4,
        tol=1e-7,
        maxiter=500,
        initial=None,
        cruise_kmh=120,
        overhead_min=4,
    ):
        started = time.perf_counter()
        demand = self.net.demand * demand_scale
        site_cap = np.full(self.S, air_capacity / self.S)
        if occupation_seconds > 0:
            site_cap = np.minimum(site_cap, road_budget * 3600 / occupation_seconds)
        tau = occupation_seconds / 3600
        constant = self.is_air * (overhead_min + np.array(self.air_dist) / cruise_kmh * 60)
        mean_service = 60 / site_cap

        def evaluate(x, derivative=False):
            volume = np.maximum(x[: self.E], 0)
            ops = np.maximum(x[self.E :], 0)
            occupancy = self.Ao @ ops * tau
            capacity = self.net.capacity * np.maximum(1 - occupancy, 0.02)
            tt = self.net.free_time * (1 + bpr_alpha * (volume / capacity) ** bpr_power)
            rho = ops / site_cap
            waiting = 0.5 * mean_service * rho / np.maximum(1 - rho, 1e-6)
            waiting += np.maximum(rho - 1, 0) * 20000
            cost = self.A.T @ tt + self.B.T @ waiting + constant + self.is_air * flight_penalty
            f, ordinary, pg, pa = self.split(cost, demand, capable, theta)
            update = np.r_[self.A @ f, self.B @ f]
            info = (tt, waiting, f, ordinary, pg, pa, occupancy, rho, cost)
            if not derivative:
                return update, info
            dv = (
                self.net.free_time
                * bpr_alpha
                * bpr_power
                * (volume / capacity) ** (bpr_power - 1)
                / capacity
            )
            do = (
                self.net.free_time
                * bpr_alpha
                * bpr_power
                * (volume / capacity) ** bpr_power
                / np.maximum(1 - occupancy, 0.02)
            )
            dw = 30 / site_cap**2 / np.maximum(1 - rho, 1e-6) ** 2
            dt = np.c_[np.diag(dv), do[:, None] * self.Ao * tau]
            dc = self.A.T @ dt
            dc[:, self.E :] += self.B.T @ np.diag(dw)
            blocks = dc[self.idx]
            eg = np.sum(pg[:, :, None] * blocks, axis=1, keepdims=True)
            ea = np.sum(pa[:, :, None] * blocks, axis=1, keepdims=True)
            df = (
                -theta
                * demand[:, None, None]
                * (
                    (1 - capable) * pg[:, :, None] * (blocks - eg)
                    + capable * pa[:, :, None] * (blocks - ea)
                )
            )
            dense = np.zeros((self.R, self.E + self.S))
            dense[self.route_index[self.valid]] = df[self.valid]
            jac = self.M @ dense
            return update, info, jac

        free_cost = self.A.T @ self.net.free_time + constant + self.is_air * flight_penalty
        init, _, _, _ = self.split(free_cost, demand, capable, theta)
        if initial is None:
            x = np.r_[self.A @ init, np.minimum(self.B @ init, site_cap * 0.5)]
        else:
            x = np.asarray(initial, float).copy()
        scale = np.r_[self.net.capacity, np.maximum(site_cap, 1)]
        residual = np.inf
        damping = 0.03
        for iteration in range(maxiter):
            y, info = evaluate(x)
            residual = float(np.max(np.abs(y - x) / scale))
            if residual < tol:
                break
            x += damping * (y - x)
            if iteration == 100:
                damping = 0.015
            if iteration == 500:
                damping = 0.008
        scale = np.r_[self.net.capacity, np.maximum(site_cap, 1)]

        def fun(z):
            y, _ = evaluate(z * scale)
            return (y - z * scale) / scale

        def jacfun(z):
            _, _, jac = evaluate(z * scale, True)
            return jac * scale[None, :] / scale[:, None] - np.eye(len(scale))

        if residual >= tol:
            lower = np.zeros(self.E + self.S)
            upper = np.r_[np.full(self.E, np.inf), np.full(self.S, 1 - 1e-9)]
            z0 = np.minimum(np.maximum(x / scale, 1e-10), upper - 1e-10)
            solution = least_squares(
                fun,
                z0,
                jac=jacfun,
                bounds=(lower, upper),
                ftol=1e-12,
                xtol=1e-12,
                gtol=1e-12,
                max_nfev=300,
            )
            candidate = solution.x * scale
            y, cinfo = evaluate(candidate)
            cres = float(np.max(np.abs(y - candidate) / scale))
            if cres < residual:
                x = candidate
                info = cinfo
                residual = cres
        self.last_residual_function = fun
        self.last_jacobian_function = jacfun
        self.last_normalised_state = x / scale
        y, info = evaluate(x)
        tt, waiting, f, ordinary, pg, pa, occupancy, rho, cost = info
        travel = self.A.T @ tt + self.B.T @ waiting + constant
        air_flow = float(f[self.is_air].sum())
        ordinary_cost = np.sum(pg * np.where(self.valid, travel[self.idx], 0), axis=1)
        zone_cost = {}
        for origin in self.net.nodes:
            mask = np.array([o == origin for o, d in self.net.od])
            zone_cost[str(origin)] = float(
                np.average(ordinary_cost[mask], weights=demand[mask])
            )
        return {
            "network": self.net.name,
            "demand_scale": demand_scale,
            "capable": capable,
            "occupation_seconds": occupation_seconds,
            "air_capacity": air_capacity,
            "road_budget": road_budget,
            "theta": theta,
            "flight_penalty": flight_penalty,
            "cruise_kmh": cruise_kmh,
            "overhead_min": overhead_min,
            "bpr_alpha": bpr_alpha,
            "bpr_power": bpr_power,
            "demand": float(demand.sum()),
            "mean_time": float(f @ travel / demand.sum()),
            "conventional_mean": float(ordinary @ travel / max(ordinary.sum(), 1)),
            "capable_mean": float((f - ordinary) @ travel / max((f - ordinary).sum(), 1)),
            "air_flow": air_flow,
            "realised_share": air_flow / demand.sum(),
            "max_occupation": float(occupancy.max()),
            "max_site_utilisation": float(rho.max()),
            "residual": residual,
            "iterations": iteration + 1,
            "runtime_s": time.perf_counter() - started,
            "zone_conventional_time": zone_cost,
            "state": x.tolist(),
            "link_time": tt.tolist(),
            "movement_error": float(abs((self.B @ f).sum() - 2 * air_flow)),
            "site_operations": (self.B @ f).tolist(),
            "link_volume": (self.A @ f).tolist(),
            "demand_error": float(abs(f.sum() - demand.sum())),
            "status": "converged"
            if residual < tol * 1.1 and rho.max() < 1 and occupancy.max() < 1
            else "failed",
        }
