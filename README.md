# LensletBench

LensletBench opens Shack–Hartmann detector observations and associates each usable spot with its declared lenslet. It estimates local wavefront slopes and optical path, checks recorded mirror calibration and control telemetry, and reads separately captured focal images. Actuator values are offline records or estimates.

## Start the workbench

Run `./start.sh` with Docker Compose and open [the local workbench](http://127.0.0.1:20651/). The app binds to loopback and stores observations and findings in the `lensletbench-251-data` volume. Use `./start.sh stop` to stop the service. The `/health` endpoint reports readiness. `LENSLETBENCH_HOST_PORT` and `LENSLETBENCH_VOLUME` allow a separate local instance.

The Dockerfile pins the base image and installs the exact versions in `requirements.lock`. To build without network access, populate `.wheelhouse` with the locked Python 3.11 wheels for the target architecture and make the pinned base image available to Docker. The browser uses local assets throughout.

## Open and measure an observation

Choose **Split pupil · reference and mirror series** in the observation list and open it. The detector view lets you inspect original pixel counts, recorded support and frame identifiers. Click the image to read a native pixel. The **Download source** action returns the observation bytes, and the **Aperture packet** includes the selected lenslet's source data and pixel provenance.

| Panel | Measurement | Readout |
| --- | --- | --- |
| Detector | Native observation | Original ADU, pupil support, lenslet bounds and frame identifiers |
| Detector | Spot identities | Local centroids, widths, flux and admissible lenslet identities |
| Pupil | Slope field | Calibrated vectors in the recorded basis and per-component support |
| Pupil | Relative wavefront | Weighted gradient integration, independent component gauges and loop closure |
| Pupil | Modal residual | Fitted pupil modes, measurement rank and residual slopes |
| Loop | Native frame timing | Shared hardware frame counters and timestamp offsets |
| Loop | Probe calibration | Influence estimates, command range and independent probe residual |
| Loop | Bounded correction | Mirror command estimate, command limits and predicted residual |
| Loop | Recorded loop replay | Measured mirror trace aligned to available recorded slope telemetry |
| Science | Focal verification | Native image support, energy, peak and on-axis ratio for independent focal exposures |

Select a measurement and press **Measure**. The visible finding name field accepts your label. **Save finding** adds it to the library. Reopen it there to view the result, reproduce the calculation from retained inputs, or download its numeric and evidence ZIPs. The **Exchange** panel checks an evidence package and can restore it to a second instance. A cross-instance restore creates new local save timestamps.

For a comparison using separate detector orientations, open **Split pupil** and **Rotated pupil**, select the second observation in the comparison control, and use **Compare independent supported slope fields** with the declared basis change. The optional science model assigns piston only from explicit user input. Local slopes recover a relative wavefront on each connected component, and focal ratios require the supplied native reference support.

## Observation sources and limits

- The five procedural teaching observations have simulated detector pixels, reference exposures, camera counters, probe commands and focal images as appropriate to each individual scene. Their sample labels identify them as procedural.
- ERIS NGS, ERIS LGS, the ERIS natural truth arm, and PAPYRUS are derived from real instrument observations in the AOT archive by Tiago Gomes, Paulo Garcia, Carlos Correia and Nuno Morujão. The bundled ZIPs repackage selected detector frames and associated arrays from the published FITS files, preserving the numerical values. The truth arm is a separate image channel of the ERIS LGS record. The original filenames, publisher checksums and derived subset checksums are in `lensletbench/fixtures/origin.json`. [Original AOT archive](https://zenodo.org/records/8192742) · [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/)
- The instrument settings determine which operations have the necessary physical scale, separate reference exposures, matched frame IDs or mirror calibration. When an observation lacks a physical conversion, the readout uses the instrument's native unit. The source download preserves imported bytes.
- Imports accept the supported ERIS and PAPYRUS AOT FITS profiles and LensletBench ZIP observations. The ZIP format uses a UTF-8 capture manifest, C-order numeric NPY arrays, explicit lenslet geometry, masks and optional telemetry. Limits are 290 MiB compressed, 325 MiB expanded, and 145 million numeric cells per array. Large imports should have memory for both retained inputs and decoded arrays.

The app is an offline analysis tool. The detector quality tools and evidence storage reuse first-party image workbench components from the same workspace. The lenslet, optical reconstruction and mirror analysis are implemented in this project.
