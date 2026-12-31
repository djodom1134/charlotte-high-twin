# Charlotte High School digital twin

An interior and exterior 3D model of Charlotte High School in Punta Gorda, Florida, with a viewer that runs in the browser.

![A 15-second flight through the twin: laser survey points become the campus, then the courtyard, halls, gym, cutaway floors, stadium and dusk](docs/tour.gif)

## Open it

On a Mac, double-click `twin/open.command`. On any other system:

    cd twin && python3 -m http.server 8765 --bind 127.0.0.1

Then open http://127.0.0.1:8765. `twin/campus.blend` is the campus for Blender, without the people, cars and flags.

- **Outside, Floor 1–3, Walk:** views of the campus. Double-click a floor to stand there. W A S D walks, and the stairs work.
- **People, cars and flags:** turns the invented life on or off.
- **Tint rooms whose layout is an estimate:** shows which rooms were not seen in any source.

## What is measured and what is not

- **Measured:** roofs, heights and outlines, from 2018 USGS lidar, county aerials and footprints. Half of the roof points are within 0.05 m of the lidar, and 90% within 0.13 m.
- **Seen in video or photos:** 60 rooms.
- **Estimated:** the other 229 rooms. Their size and layout are guesses that fit the building.
- **Invented:** all people, vehicles and backpacks. No real person or car is shown. Parked cars stand in painted stalls, but which stalls are full is random. The buses on Cooper Street are placed by guess.

## Layout

- `twin/`: the finished viewer and model
- `src/campus/`: geometry, materials, people, cars and the viewer source
- `run/chs/`: scripts for this site; `NOTES.md` has the frame, sources and rebuild steps
- `run/assets/`: scripts that download and inspect the free models and textures

A rebuild also needs the survey data and source models, which are not in the repository. Some scripts use fixed local paths.

See [CREDITS.md](CREDITS.md) for the licences of the models and textures.
