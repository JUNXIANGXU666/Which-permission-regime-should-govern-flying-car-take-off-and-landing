"""Draw Figure 6 from locally generated layers using ArcGIS Pro."""

import json
from pathlib import Path

import arcpy

ROOT = Path(__file__).resolve().parents[1] / "work"
import sys

if len(sys.argv) != 2:
    raise SystemExit("Supply a blank ArcGIS Pro project as the only argument.")

p = arcpy.mp.ArcGISProject(str(Path(sys.argv[1]).resolve()))
p.updateStyles(["ArcGIS 2D"])
if p.listMaps() or p.listLayouts():
    raise ValueError("Use an empty project without maps or layouts.")
p.homeFolder = str(ROOT / "city/gis")
l = p.createLayout(20, 17, "CENTIMETER", "Observed throughput and capacity requirements")
manifest = json.loads((ROOT / "city/gis/input_manifest.json").read_text(encoding="utf8"))
NAVY = [35, 58, 72, 100]
TEAL = [89, 127, 127, 100]
BLACK = [40, 44, 47, 100]


def rect(x, y, w, h):
    return arcpy.Polygon(
        arcpy.Array(
            [
                arcpy.Point(x, y),
                arcpy.Point(x + w, y),
                arcpy.Point(x + w, y + h),
                arcpy.Point(x, y + h),
                arcpy.Point(x, y),
            ]
        )
    )


def text(x, y, string, size=9.5, bold=False, name=None):
    return p.createTextElement(
        l,
        arcpy.Point(x, y),
        "POINT",
        string,
        size,
        "Arial",
        "Bold" if bold else "Regular",
        name=name or string[:30],
    )


def symbol(layer, colour, size, outline=None):
    s = layer.symbology
    s.updateRenderer("SimpleRenderer")
    s.renderer.symbol.color = {"RGB": colour}
    s.renderer.symbol.size = size
    if outline is not None:
        s.renderer.symbol.outlineColor = {"RGB": outline}
        s.renderer.symbol.outlineWidth = 0.6
    layer.symbology = s


def native_north(mf, x, y, city):
    na = l.createMapSurroundElement(
        arcpy.Point(x, y),
        "NORTH_ARROW",
        mf,
        p.listStyleItems("ArcGIS 2D", "North_Arrow", "ArcGIS North 1")[0],
        city + " north arrow",
    )
    c = na.getDefinition("V3")
    marker = arcpy.cim.CreateCIMObjectFromClassName("CIMVectorMarker", "V3")
    marker.enable = True
    marker.size = 17
    marker.frame = {"xmin": 0, "ymin": 0, "xmax": 10, "ymax": 20}
    graphic = arcpy.cim.CreateCIMObjectFromClassName("CIMMarkerGraphic", "V3")
    graphic.geometry = {"rings": [[[1, 0], [5, 20], [9, 0], [5, 4], [1, 0]]]}
    fill = arcpy.cim.CreateCIMObjectFromClassName("CIMSolidFill", "V3")
    fill.enable = True
    colour = arcpy.cim.CreateCIMObjectFromClassName("CIMRGBColor", "V3")
    colour.values = BLACK
    fill.color = colour
    poly = arcpy.cim.CreateCIMObjectFromClassName("CIMPolygonSymbol", "V3")
    poly.symbolLayers = [fill]
    graphic.symbol = poly
    marker.markerGraphics = [graphic]
    ps = arcpy.cim.CreateCIMObjectFromClassName("CIMPointSymbol", "V3")
    ps.symbolLayers = [marker]
    c.pointSymbol.symbol = ps
    c.northType = "GridNorth"
    na.setDefinition(c)
    na.elementWidth = 0.32
    na.elementPositionX = x
    na.elementPositionY = y
    text(x - 0.10, y + 0.55, "N", 9.5, True, city + " north label")
    return na


report = []
legend_symbols = []
for i, item in enumerate(manifest):
    city = item["city"]
    gpkg = ROOT / item["path"]
    arcpy.env.workspace = str(gpkg)
    fcs = arcpy.ListFeatureClasses()
    print(city, "layers", fcs, flush=True)
    roads = str(gpkg / next(v for v in fcs if v.endswith("roads")))
    points = str(gpkg / next(v for v in fcs if v.endswith("count_points")))
    m = p.createMap(city, "MAP")
    m.spatialReference = arcpy.SpatialReference(27700)
    for layer in list(m.listLayers()):
        m.removeLayer(layer)
    minor = m.addDataFromPath(roads)
    minor.name = "Other roads"
    minor.definitionQuery = "map_class = 'Other roads'"
    symbol(minor, [205, 210, 212, 100], 0.22)
    major = m.addDataFromPath(roads)
    major.name = "Main roads"
    major.definitionQuery = "map_class = 'Main roads'"
    symbol(major, [140, 151, 156, 100], 0.48)
    for band, colour, label in [
        (1, [255, 255, 255, 100], "At most 900"),
        (2, TEAL, "900 to 1,800"),
        (3, NAVY, "More than 1,800"),
    ]:
        layer = m.addDataFromPath(points)
        layer.name = label
        layer.definitionQuery = f"cap_band = {band}"
        symbol(layer, colour, 5.6, NAVY)
        if i == 0:
            legend_symbols.append(layer.getDefinition("V3").renderer.symbol)
    x = 0.45 + i * 9.9
    mf = l.createMapFrame(rect(x, 3.3, 9.2, 12.5), m, city + " map frame")
    mf.camera.setExtent(arcpy.Extent(*item["bbox"]))
    mf.camera.heading = 0
    cim = mf.getDefinition("V3")
    if cim.graphicFrame and cim.graphicFrame.borderSymbol:
        for s in cim.graphicFrame.borderSymbol.symbol.symbolLayers:
            if hasattr(s, "width"):
                s.width = 0.35
    mf.setDefinition(cim)
    text(x, 16.22, f"({chr(97 + i)}) {city}", 11, True)
    text(x, 15.85, f"{item['points_2025']} observed count locations", 9)
    na = native_north(mf, x + 8.65, 14.55, city)
    sb = l.createMapSurroundElement(
        arcpy.Point(x + 0.2, 2.65),
        "SCALE_BAR",
        mf,
        p.listStyleItems("ArcGIS 2D", "Scale_bar", "Scale Line 1 Metric")[0],
        city + " scale bar",
    )
    c = sb.getDefinition("V3")
    c.units = {"uwkid": 9036}
    c.unitLabel = "km"
    c.division = 2
    c.divisions = 2
    c.subdivisions = 0
    c.divisionsBeforeZero = 0
    c.fittingStrategy = "AdjustFrame"
    for ref in [c.labelSymbol, c.unitLabelSymbol]:
        ref.symbol.fontFamilyName = "Arial"
        ref.symbol.fontStyleName = "Regular"
        ref.symbol.height = 9
    sb.setDefinition(c)
    sb.elementPositionX = x + 0.2
    sb.elementPositionY = 2.65
    extent = mf.camera.getExtent()
    report.append(
        {
            "city": city,
            "map": m.name,
            "frame": mf.name,
            "crs": m.spatialReference.factoryCode,
            "extent": [extent.XMin, extent.YMin, extent.XMax, extent.YMax],
            "camera_scale": mf.camera.scale,
            "layers": [z.name for z in m.listLayers()],
            "scale_bar_frame": sb.mapFrame.name,
            "north_arrow_frame": na.mapFrame.name,
            "north_type": na.getDefinition("V3").northType,
            "scale_division_km": sb.getDefinition("V3").division,
            "scale_divisions": sb.getDefinition("V3").divisions,
            "point_count": item["points_2025"],
        }
    )
text(0.45, 2.15, "Required approach capacity (vehicles/h)", 9.5, True)
for x, ref, label in zip(
    [0.7, 5.0, 10.0], legend_symbols, ["At most 900", "900 to 1,800", "More than 1,800"]
):
    g = p.createGraphicElement(l, arcpy.Point(x, 1.65), name="Legend " + label)
    c = g.getDefinition("V3")
    c.graphic.symbol = ref
    g.setDefinition(c)
    g.elementWidth = 0.22
    g.elementHeight = 0.22
    text(x + 0.35, 1.53, label, 9.5)
text(0.45, 0.85, "Roads: Contains OS data © Crown copyright and database right 2026.", 8)
text(0.45, 0.42, "Counts: Department for Transport, 2025. Open Government Licence v3.0.", 8)
project = ROOT / "city/gis/City_permission_maps.aprx"
p.saveACopy(str(project))
out = ROOT / "figures"
out.mkdir(exist_ok=True)
pdf = out / "Figure_6.pdf"
png = out / "Figure_6.png"
l.exportToPDF(
    str(pdf),
    resolution=600,
    image_quality="BEST",
    embed_fonts=True,
    georef_info=False,
    layers_attributes="NONE",
)
l.exportToPNG(str(png), resolution=600, color_mode="24-BIT_TRUE_COLOR")
