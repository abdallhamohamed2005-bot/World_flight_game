# Global Earth Flight Simulator 3D

**Student:** Abdallah Mohamed  
**ID:** 231005623  
**Course:** Computer Graphics  
## Gameplay Trailer
NOTE: THIS TRAILER IS IN LOW QUALITY BECAUSE THE MAXIMUM FOR GITHUB US UPLOAD IS 10MB



https://github.com/user-attachments/assets/78fa28a7-2987-42cf-abce-9f4b28319f6a


---

## Project Overview

**Global Earth Flight Simulator 3D** is a real-time 3D flight simulation and aerial combat game built strictly with **Python**, **Pygame**, and **OpenGL / GLSL (ModernGL)**.

### Key Features
- **Global World & 195 Countries**: Full Earth coordinate atlas with airports across 195 countries, live territory/ocean border banners, real-world biomes (yellow sand deserts, sandy coastal beaches, streaming 3D forests, meandering Nile River with ripples & reflections), ocean ships, Downtown Cairo (West El Balad) & Cairo Tower, Pyramids of Giza & Great Sphinx, and iconic global landmarks.
- **True 3D PBR Cockpit & Freelook**: Interactive 3D cockpit with clear windshield, side windows, animated flight yokes, moving throttle levers, live PFD/ND/EICAS avionics displays, windshield rain streaks, and mouse freelook (`Right-Click Drag` or `[ALT]`, reset with `[HOME]` / middle-click).
- **Dynamic Atmosphere & Lighting**: 24-hour celestial sun/moon cycle, shadow mapping, volumetric cloud layers, rain/thunderstorm weather with electric lightning sky flashes & 3D bolts, full-length dotted runway night lights, and mesh-anchored aircraft navigation/strobe/beacon lights.
- **Three Game Modes**:
  - **Commercial Pilot**: Free Flight sandbox & Career contracts (Medical Emergency, VIP Charter) with landing physics, wind advisories, fuel & recharging boost bar.
  - **Army Pilot (War Mode)**: F-15 Eagle fighter jet dogfights in historical war theaters with enemy AI squadrons, target lock reticles, cannon fire, ground explosions, and persistent kill highscores.
  - **Story Mode Campaign (`Flight 7500`)**: 4-Act narrative campaign with auto-save (`CONTINUE` / `NEW GAME`), MP4 & in-engine 3D cutscenes, emergency engine-fire landing with flashing runway rescue vehicles, dawn F-15 scramble takeoff, cinematic boss approach, multi-phase Boss Jet fight, dramatic finale, and credits.
- **Audio & GTA-Style FM Radio**: Hold `[R]` to open the live FM Radio Wheel (`Radio 9090`, `On Sport FM`, `Sha3by FM`, `Hits Radio`), plus dynamic engine, weather, combat, and story voice/music tracks.

---

## Credits
- **Created & Engineered by:** Abdallah Mohamed (`231005623`) — Computer Graphics
- **Vocals by:** Youssef Ghoniem

---

## Requirements

- **Python 3.10+** (tested on Python 3.14 on Windows with OpenGL 3.3+ GPU support)
- Python packages:
  ```bash
  pip install pygame-ce moderngl numpy pillow scipy
  ```

---

## How to Run

1. Open a terminal in the project folder:
   ```powershell
   cd "C:\GAMAGM\Computer Graphics"
   ```
2. Install the required packages (if not already installed):
   ```powershell
   pip install pygame-ce moderngl numpy pillow scipy
   ```
3. Launch the game:
   ```powershell
   python main.py
   ```

### Basic Controls
| Key | Action |
|---|---|
| `W` / `S` | Throttle / Pitch control |
| `A` / `D` or `Left` / `Right` | Roll / Steer |
| `Up` / `Down` | Pitch Up / Down |
| `Shift` / `X` | Speed Boost / Afterburner |
| `Space` | Fire 20mm Vulcan Cannon (Fighter Jet) / Level Assist (Airliner) |
| `C` | Switch Camera (`Chase` / `Cockpit` / `Wide`) |
| `Right-Click Drag` / `Alt` | Mouse Freelook (`Middle-Click` / `Home` to center) |
| `V` / `B` | Flaps / Brakes |
| `Hold R` | GTA-Style FM Radio Wheel |
| `G` | Cycle Weather |
| `Tab` | Toggle Full Earth Map |
| `M` / `Esc` | Return to Main Menu |

---

## Notes on Excluded Large Assets (> 100 MB)

To comply with GitHub's 100 MB single-file limit, `.gitignore` excludes auto-generated `.npz` geometry caches (automatically rebuilt on launch) as well as three raw assets larger than 100 MB:
- `assets/city/paris/textures/paris.obj`
- `assets/Airport/terminal3.obj`
- `assets/cut scenes/Funeral Scene.mp4`

The game handles missing optional assets gracefully with clean built-in fallbacks.
