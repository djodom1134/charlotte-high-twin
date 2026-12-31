# Charlotte High School twin: working notes
Frame (run/chs/geo.py, frame.json): metres, origin 26.92706,-82.03912, +x east, +y north, rotated -0.6034 deg, z=0 at campus ground (2.28 m NAVD).
Sources: 2018 USGS lidar gis/pts.npy (x,y,z,class,return,nreturns,intensity) = truth for roofs/heights; county aerials 2024/25/26 at 0.118 m (geo.ortho); county footprints gis/foot_local.json; Street View Feb 2026 (Cooper St x=-40, Carmalita y~300, Ann St 2023 at 200,-107); homes.com drone obliques (view in browser only); ref/ajax-* interiors (classroom, science lab, media center), ref/pbk-* exterior, ref/rs-207620[3-9] arts center (rs-2076201 is a DIFFERENT venue; also b027,b028,b033,b034,b035,b036,b038-b041 are other venues).
Aerial leans: roofs in 2026 ortho sit ~2 m E of lidar. Ground agrees better; use lidar for buildings.
Video lipdub (2019), route: 8s front door of historic bldg A (0,-1) -> lobby -> elevator A126 -> N exit 44s -> under bridge going N (5,30..78) 48-76s -> NW wing hall E 80-116 -> lobby+stair 120-136 -> hall 140-160 -> media center lobby 176-230 -> glazed E gallery S 232-300 -> cafeteria 304-322 -> gym hall 328-356 (wrestling 336) -> gym 360-388 -> SE pavilion lobby+stair 392-430 -> up, academic bldgs 436-480 -> link w/ sash windows 484-492 -> bldg A 2nd floor 496-514 -> bridge upper deck 516-532 -> courtyard view E from bridge pavilion 536-556.
No signage/people/party decoration/cars. New building at NE (278-318,143-177) = aviation hangar, under construction in the 2026 aerial; modelled finished, estimated.
Paint now: tan/yellow everywhere incl. arts center block (2009 photos show grey).

## Rebuild and check
zsh run/chs/all.sh 48 1.8 (quick) or 160 1.8 (final, ~2.5 min); then copy out/chs.glb to twin/campus.glb and src/campus/web/* to twin/.
rooms.py = picture of every room; uitest.py = buttons, search, walking, all stairs; roofcheck.py = roof heights against lidar; cmp.py = aerial against model; shot.py = any viewpoint.
Light: wall probes are sampled at 6 mm and 13 cm and the unblocked one is kept (sills, boards and readers buried the near one).
Cooper Street strip, accessible bays, crossings and island lamps are traced by hand from the 2026 aerial and Feb 2026 Street View (ground.py ROAD, DRIVE, FRONT_TREES, HATCH, LAMPS).
Seen in video/photos: 60 rooms. Estimated: 229 rooms (est=True, tinted in the viewer).

## Life layer (people, cars, grass, flags)
life.py places everything and writes out/life/; src/campus/web/life.js draws it. pack.sh copies the build into twin/. fps.py measures frame rate.
Flagpole (-17,-13.8): concrete pad and shadow in the 2026 aerial, lidar column, US flag over Florida flag in the architect's photo.
Invented: every person and car, stall occupancy, buses on Cooper Street. Fewer people and cars show outside school hours.
Surfaces: scans.py recolours CC0 scans; `extras.var` in the GLB drives the anti-repeat shader in app.js patch().
