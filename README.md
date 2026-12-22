# Which permission regime should govern flying-car take-off and landing

How much road space can a city give to take-off and landing before drivers lose more time than flying saves? The code compares road travel alone with three ways of granting access to sites that a city has already assessed.

| Option | What changes for travellers |
| --- | --- |
| Road only | All trips use the road network. This is the reference for each comparison. |
| Designated | Flights use six sites where take-off and landing leave road capacity intact. |
| Off-street | Vehicles enter and leave twelve sites with a short interruption to road traffic. |
| Kerbside | Vehicles can use any candidate site. Each movement draws on the road capacity available at that site. |

## Read the results

Start with [the main network comparisons](results/network/reference.csv). For example, filter to `grid`, demand scale `1` and road budget `0.6`. At five approach-seconds per movement, kerbside access cuts mean journey time by 0.91%. At thirty approach-seconds it raises mean journey time by 0.90%. The [break-even table](results/network/crossings.csv) shows where the sign changes as traffic increases.

The [results guide](RESULTS.md) links the tables to the questions they answer. It also explains how to check results for conventional drivers, compare closure schedules and count the network cases. All 28 tables open as UTF-8 CSV files.

## Run a comparison

Use Python 3.11 in a fresh environment. Run the commands from the top level of this repository. The small grid example needs no external data.

```sh
python -m pip install -r requirements.txt
python run.py grid
```

The two analyses below can run separately. The input commands retrieve files directly from their publishers. See [data sources and editions](SOURCES.md) for the files, filters, credits and optional map layers.

### Network analysis

```sh
python src/inputs.py sioux
python run.py network
python run.py compare
python run.py network-figures
```

The network analysis builds the grid, reads Sioux Falls and assigns traffic to road and flight itineraries. It uses the saved scenario specifications in [design](design), so each comparison uses the same demand and vehicle assumptions as the corresponding archived result. Replicating all network cases requires substantially more computation than the grid example. The assignment stages use up to six worker processes.

### Bristol and Manchester

```sh
python src/inputs.py counts
python run.py cities
python run.py compare
python run.py city-figure
```

The city analysis uses directional traffic counts to estimate the approach capacity needed to accommodate interruptions. It follows queues over twelve hours under alternative closure schedules. The [map instructions](SOURCES.md#road-maps) cover Figure 6 separately.

## Compare local and archived results

The programs write local files to `work/`. The archived tables in [results](results) remain unchanged. The exporter uses their headings and expected row counts. The comparison command matches each local table to its archived counterpart by case identifiers or scenario settings. It compares numerical values with a relative tolerance of 0.00001 and an absolute tolerance of 0.000001. It checks both analyses if both are present.

Several stages reuse completed calculations in `work/`. Use a fresh working directory for a different design or a new edition of an input file. The [source code](src) includes the [assignment model](src/assignment.py), [permission choices](src/decisions.py) and [queue calculations](src/queue_model.py).

## Licence

The [MIT License](LICENSE) covers the original code, documentation, scenario specifications and model results. The source publishers set the terms for their own data.
