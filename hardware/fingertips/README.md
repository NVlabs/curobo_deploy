<!-- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. -->
<!-- SPDX-License-Identifier: Apache-2.0 -->

# Printable YAM fingertips

Print two identical sets of these four parts to equip both sliding jaws of
the YAM linear-4310 gripper. The flat-toe assembly has a rigid base with tapered
sidewalls, a keyed mounting plate, a ribbed TPU fingertip, and a rigid toe shoe.

The supplied STLs use **millimetres**, are aligned to the print bed, and
should be imported into your slicer at **100% scale**.

| Part | Print file | Material | Quantity per gripper |
| --- | --- | --- | --- |
| Keyed mounting plate | [mounting_plate.stl](stl/mounting_plate.stl) | Rigid plastic | 2 |
| Finger base | [finger_base.stl](stl/finger_base.stl) | Rigid plastic | 2 |
| Ribbed fingertip | [fingertip.stl](stl/fingertip.stl) | TPU; source design specifies Overture TPU | 2 |
| Flat toe shoe | [toe_shoe.stl](stl/toe_shoe.stl) | Rigid plastic | 2 |

Both jaws use the same parts; no mirrored print is needed. The assembled
reach from jaw face to toe is 119 mm, with 45.4 mm of nominal straight TPU
contact and 20 mm TPU thickness. The flat toe shoe is 30 mm long, with a
rounded nominal 6 x 2 mm end.

![Exploded assembly, from top: mounting plate, rigid base, TPU fingertip, and toe shoe](assembly_exploded.png)

## Hardware

Use M3 x 0.5 ISO 7380-1 button-head screws and regular DIN 934 M3 hex nuts
(5.5 mm across flats, 2.4 mm thick). Screw lengths are measured under the head.

| Connection | Per finger | Per gripper |
| --- | --- | --- |
| Base to mounting plate | 2 M3 x 16 screws, 2 nuts | 4 screws, 4 nuts |
| TPU root to base | 3 M3 x 28 screws, 3 nuts | 6 screws, 6 nuts |
| Toe shoe to TPU | 2 M3 x 16 screws, 2 nuts | 4 screws, 4 nuts |
| Mounting plate to sliding jaw | Reuse original jaw fasteners | Reuse original jaw fasteners |

A complete gripper needs **8 M3 x 16 screws, 6 M3 x 28 screws, and 14 nuts**,
plus the original jaw fasteners. Button heads use a 2 mm hex driver. The toe
shoe requires button heads; standard socket-cap heads also fit the base-to-plate
seats. The modeled fastener seats omit washers and locking/flange nuts.

## Printing

- **Base:** use the supplied mounting-cap-down orientation. The broad outer
  walls taper to a nominal 0.8 mm rim with an R0.25 outer round; take care
  around this rim when removing supports. All five nut seats have upward-facing
  45-degree roofs.
- **Mounting plate:** use the supplied bed alignment. Clear the locating key
  and jaw screw bores after printing.
- **TPU fingertip:** print with its broad face flat on the bed and keep all
  twelve rib openings clear. Use a material profile qualified on your printer.
- **Toe shoe:** print with the wide socket rim down and the narrow end up.
  Bores, head recesses, and nut-seat roofs face upward. Choose supports for
  other cavities as required by your printer and material.

Inspect the slicer's dimensions and toolpaths before printing. Printer
presets, temperatures, infill settings, and G-code have not been qualified
for this package.

## Assembly

1. Remove supports and debris. Test-fit the nuts, locating key, and mating
   faces. The TPU-root nut seats are 5.8 mm across flats and 2.6 mm deep;
   the base-to-plate nut seats are 3.3 mm deep.
2. Attach the keyed mounting plate to the sliding jaw with the original
   screws, before installing the base, so both screw-head reliefs remain accessible.
3. Seat the base on the plate key with the jaws open. Load two nuts into
   the inside seats and install two M3 x 16 screws from the outside. Tighten
   evenly and check that the tips remain below the inside face; nominal
   recess is about 0.3 mm.
4. Seat the matching TPU root in the base socket. Load three nuts into the
   full-depth seats and install three M3 x 28 screws from the opposite face.
   Tighten without crushing the TPU. The nominal screw tips project about
   1 mm past the outside wall; check clearance and full nut engagement.
5. Load two nuts into the toe shoe's rear seats. Slide the shoe over the
   solid TPU toe, align both holes, and insert two M3 x 16 button-head screws
   from the gripping face. They run front to rear across the shallow toe.
   Tighten evenly without crushing the TPU. Heads and tips should remain
   inside the rigid recesses; nominal tips stay at least 0.5 mm inside the rear
   envelope.
6. Apply friction tape to the gripping face if required, leaving mating
   faces, screw access, and rib openings clear. Repeat with the same four
   printed parts on the other jaw. Inspect every nut, screw tip, and mating surface.
7. **Set the jaw travel limit before closure.** The modeled closed pose has
   3.9 mm of rigid-shoe overlap. Opening one jaw an additional 5 mm gives about
   1.1 mm of modeled clearance. Establish the travel limit from the clearance
   of your printed assembly.

The mounting interface is specific to the YAM sliding jaws. Other grippers
need a compatible mounting interface and appropriate travel limits.

## Source and verification

[manifest.json](manifest.json) records the source commit, CAD and instruction
hashes, file hashes, millimetre bounds, and independent STL checks. Verify the
downloaded meshes and illustration from this directory with:

```bash
sha256sum -c SHA256SUMS
```

These are manufacturing meshes with individual print placements. The
[runtime robot model](../../robot_controllers/yam_controller/assets/README.md)
uses assembled meshes in metres and a shared robot frame. The print base has
tapered sidewalls; the runtime base meshes do not include that taper. Regenerate
the assembled visual and collision meshes from the print kit's CAD geometry
to match a robot fitted with these parts.

CAD and mesh checks establish geometry and nominal fit. Validate print finish
and loaded strength on your printed assembly.

Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
Licensed under [Apache-2.0](../../LICENSE).
