<div align="center">

<img src="plugins/antigravity-visualocean/assets/logo.svg" width="68" alt="VisualOcean" />

# VisualOcean · 忆海

**Visual memory for AI coding agents.**<br>
When your agent builds a page, draws an illustration or lays out a 3D scene, it can ask VisualOcean about colors, lighting and placement.<br>
Build a memory from your own images or choose from [16 profiles at age 10](docs/CHARACTERS.md), [B1 at age 20](docs/B1_20yr.md) and [B1 at age 27 (V6.4 Seven-Eye)](docs/B1_27yr.md). [Releases](https://github.com/santzhm186/visualocean-community/releases)

[简体中文](README.md#zh) · [V6.4 FPS benchmark](#v64-fps) · [Grok 5-tier ladder](#grok-5tier) · [V6.2 blind scores](#scores) · [DSH 0.3 vinyl A/B](examples/dsh_vinyl_ab/) · [Compare results](https://hncszqt.art/#compare) · [Blind test](https://hncszqt.art/#blind) · [YouTube](https://www.youtube.com/watch?v=4DX3KUbpEUU) · [Bilibili](https://www.bilibili.com/video/BV1DZCCzeEhq/) · [Quickstart](#quickstart)

</div>

<a id="v64-fps"></a>

## V6.4 Godot 4.7.2 FPS benchmark · Three models (OFF vs V6.4 Pro 80)

All three models ran at **matched High reasoning** on the **byte-identical 905-character Godot 4.7.2 FPS prompt** (zero style, palette or lighting words; cover, raised platforms, two weapons, two enemy types, menus and HUD built purely with Godot nodes and GDScript). Every `ON` run used the 27-year seven-eye bundle **`B1_27yr_V6.4`** (`1,036,901` impressions, `1,689,567` seven-eye nodes) under the V6.4 6-Step Creator Engine (`Pro @ 80%`) with Pure-Score Regression Brake. All six projects passed Godot 4.7.2 native GPU verification (`1280×720`) with **0 script errors, 0 runtime errors and 0 brand leaks**.

| VisualOcean OFF | VisualOcean V6.4 Pro 80 · `B1_27yr_V6.4` |
|:---:|:---:|
| ![钢铁防线 · DeepSeek Flash · High · OFF](docs/assets/fps_v64/dsh-flash-high-off.png)<br>钢铁防线 · DeepSeek Flash · High · OFF<br>857 meshes · OKLab 73.0% · 5,229 lines | ![烬垒防线 · DeepSeek Flash · High · V6.4 Pro 80](docs/assets/fps_v64/dsh-flash-high-v64pro80.png)<br>烬垒防线 · DeepSeek Flash · High · **V6.4 Pro 80**<br>**1,143 meshes (+33%)** · **OKLab 99.3%** · 5,373 lines |
| ![钢铁堡垒 · Gemini 4 Neo · High · OFF](docs/assets/fps_v64/agy-neon-high-off.png)<br>钢铁堡垒 · Gemini 4 Neo · High · OFF<br>177 meshes · OKLab 62.2% · 3,466 lines | ![铁穹协议 · Gemini 4 Neo · High · V6.4 Pro 80](docs/assets/fps_v64/agy-neon-high-v64pro80.png)<br>铁穹协议 · Gemini 4 Neo · High · **V6.4 Pro 80**<br>**401 meshes (+127%)** · **OKLab 97.4%** · 3,549 lines |
| ![钢铁前线 · Grok 4.7 · High · OFF](docs/assets/fps_v64/grok-47-high-off.png)<br>钢铁前线 · Grok 4.7 · High · OFF<br>87 meshes · OKLab 66.4% · 1,883 lines | ![锈原哨所 · Grok 4.7 · High · V6.4 Pro 80](docs/assets/fps_v64/grok-47-high-v64pro80.png)<br>锈原哨所 · Grok 4.7 · High · **V6.4 Pro 80**<br>**144 meshes (+66%)** · **OKLab 100.0%** · 1,710 lines |

<details>
<summary>Main menus (all 3 models moved from flat 2D dark cards to live 3D scene menus) &amp; full metrics</summary>

| VisualOcean OFF (Main Menu) | VisualOcean V6.4 Pro 80 (Main Menu) |
|:---:|:---:|
| ![DS OFF Menu](docs/assets/fps_v64/dsh-flash-high-off-menu.png)<br>DeepSeek Flash · High · OFF | ![DS Pro 80 Menu](docs/assets/fps_v64/dsh-flash-high-v64pro80-menu.png)<br>DeepSeek Flash · High · V6.4 Pro 80 |
| ![Neo OFF Menu](docs/assets/fps_v64/agy-neon-high-off-menu.png)<br>Gemini 4 Neo · High · OFF | ![Neo Pro 80 Menu](docs/assets/fps_v64/agy-neon-high-v64pro80-menu.png)<br>Gemini 4 Neo · High · V6.4 Pro 80 |
| ![Grok OFF Menu](docs/assets/fps_v64/grok-47-high-off-menu.png)<br>Grok 4.7 · High · OFF | ![Grok Pro 80 Menu](docs/assets/fps_v64/grok-47-high-v64pro80-menu.png)<br>Grok 4.7 · High · V6.4 Pro 80 |

| Model | Mode | Time | GDScript Lines | 3D Meshes | OKLab Alignment | Combat Luma | Closed-Loop Reflect &amp; Regression Brake |
|:---|:---|---:|---:|---:|---:|---:|:---|
| DeepSeek Flash · High | OFF | 26.6m | 5,229 | 857 | 73.0% | 11.3 | 0 rounds |
| DeepSeek Flash · High | **V6.4 Pro 80** | 28.0m | 5,373 | **1,143 (+33%)** | **99.3%** | 24.5 | 2 rounds monotonic (`0.611 → 0.589`) |
| Gemini 4 Neo · High | OFF | 8.0m | 3,466 | 177 | 62.2% | 20.5 | 0 rounds |
| Gemini 4 Neo · High | **V6.4 Pro 80** | 14.3m | 3,549 | **401 (+127%)** | **97.4%** | 58.9 | 3 rounds monotonic (`0.561 → 0.542`) |
| Grok 4.7 · High | OFF | 6.1m | 1,883 | 87 | 66.4% | 50.6 | 0 rounds |
| Grok 4.7 · High | **V6.4 Pro 80** | 8.2m | 1,710 | **144 (+66%)** | **100.0%** | 65.4 | 3 rounds (6 reflects); Regression Brake caught R2 menu drift and restored it |

</details>

<a id="grok-5tier"></a>

## Grok 4.7 High five-tier progression · `OFF → Pro → ProMAX → ProMAAAAAAX → No Mercy`

Under `Pro 80`, Grok 4.7 High adopted the palette cleanly (`100%` OKLab) but stopped at 1,710 lines and 144 untextured block meshes. To test whether **pure memory & physics feedback** (still zero style words, zero hardcoded aesthetic templates) can unlock a reluctant model's ceiling, we ran the **exact same 905-character prompt** on Grok 4.7 High across all five V6.4 creator modes:

- **`Pro 80`**: 6-step creator pipeline (`Theme → Scope → 3D/2D Composition → Objects → Greybox Forms/PBR → Lighting → Color`), weakest-link audit and Pure-Score Regression Brake.
- **`ProMAX 100%`**: Adds seven-eye SAM2 structural decomposition (`vo_v6_decompose_archetype`), emergent recall-side game-memory HUD zones (emitted only when memory resonates with game/interactive screens), Entropy-Eye-governed richness targets, and CPU visual complexity audit.
- **`ProMAAAAAAX 100%`**: Adds **Foveated Multi-Scale Recall** (3 sky-clamped visual-saliency crops + local center 7-eye neural reflection), **3-Band Spatial Frequency Spectrum** (Low macro / Mid structure / High micro-surface texture derived from the Entropy Eye), 2D HUD zone masking during 3D reflection, and an elastic memory-anchored gate (up to 5 rounds).
- **`PRO MAAAAAAAAAAX No Mercy 100%`**: Explicit opt-in hard-rule mode (up to 6 rounds, zero convergence shortcut, mandatory frozen impression cross-check, `>= 2` procedural micro-texture generators, all 3 fovea crops + global 3-band + local 7-eye + Regression Brake must clear).

| Main Menu | First-Person Combat |
|:---:|:---:|
| ![Grok OFF Menu](docs/assets/fps_v64/grok-47-high-off-menu.png)<br>**1. OFF** · 钢铁前线 · 6.1m | ![Grok OFF Combat](docs/assets/fps_v64/grok-47-high-off.png)<br>87 meshes · OKLab 66.4% · Hi-freq texture **12.9%** · Flat patches **52%** |
| ![Grok Pro 80 Menu](docs/assets/fps_v64/grok-47-high-v64pro80-menu.png)<br>**2. V6.4 Pro 80** · 锈原哨所 · 8.2m | ![Grok Pro 80 Combat](docs/assets/fps_v64/grok-47-high-v64pro80.png)<br>144 meshes · OKLab **100%** · Hi-freq texture **14.3%** · Flat patches **53%** |
| ![Grok ProMAX Menu](docs/assets/fps_v64/grok-47-high-v64promax100-menu.png)<br>**3. V6.4 ProMAX 100%** · 赤砂防线 · 8.3m | ![Grok ProMAX Combat](docs/assets/fps_v64/grok-47-high-v64promax100.png)<br>**357 meshes** · OKLab **100%** · Hi-freq texture **19.8%** · Flat patches **44%** |
| ![Grok ProMAAAAAAX Menu](docs/assets/fps_v64/grok-47-high-v64promaaaaaax100-menu.png)<br>**4. V6.4 ProMAAAAAAX 100%** · 锈垒突击 · 8.9m | ![Grok ProMAAAAAAX Combat](docs/assets/fps_v64/grok-47-high-v64promaaaaaax100.png)<br>**548 meshes** · OKLab **100%** · Hi-freq texture **27.3%** · Flat patches **37%** |
| ![Grok No Mercy Menu](docs/assets/fps_v64/grok-47-high-v64nomercy100-menu.png)<br>**5. V6.4 No Mercy 100%** · 掩体战线 · 15.2m | ![Grok No Mercy Combat](docs/assets/fps_v64/grok-47-high-v64nomercy100.png)<br>**764 meshes (1,046 Node3D)** · OKLab **100%** · Hi-freq texture **45.5%** · Flat patches **30%** (0 barren zones) |

| Tier (`Grok 4.7 High`) | Game | Time | Lines | 3D Meshes | Hi-Freq Texture | Flat Patches | OKLab | Errors | Closed-Loop Notes |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|:---|
| `1. OFF` | 钢铁前线 | 6.1m | 1,883 | 87 | 12.9% | 52% | 66.4% | 0 / 0 | Baseline (2D black menu, flat untextured blocks) |
| `2. V6.4 Pro 80` | 锈原哨所 | 8.2m | 1,710 | 144 (+66%) | 14.3% | 53% | 100.0% | 0 / 0 | Live 3D menu + palette lock; Regression Brake rescued R2 drift |
| `3. V6.4 ProMAX 100%` | 赤砂防线 | 8.3m | 1,730 | 357 (+310%) | 19.8% | 44% | 100.0% | 0 / 0 | Multi-tier decomposed structures + emergent 4-zone HUD; still untextured |
| `4. V6.4 ProMAAAAAAX 100%` | 锈垒突击 | 8.9m | 2,135 | 548 (+530%) | 27.3% | 37% | 100.0% | 0 / 0 | 5 procedural micro-texture generators; stopped at R2 citing soft advisory wording |
| **`5. V6.4 No Mercy 100%`** | **掩体战线** | **15.2m** | **2,130** | **764 (+778%)** | **45.5%** | **30%** | **100.0%** | **0 / 0** | **Read `impression_final.md`, 24 texture/normal setups, R3 Regression Brake blocked noise-spam cheese, R6 cleared `NO_MERCY_PASSED_APPROVED` (0 blockers)** |

## Earlier V6.2 ten-game Godot FPS blind benchmark

Every model got the same brief for a shooter with cover, raised platforms, two weapons and two enemy types. The models chose the colors and style. Six runs used B1 at age 20 with 85% strength. Four ran with VisualOcean off. Each image shows frame 245 of a game. The score below it is the [average of three blind AI reviews](#scores) out of 10.

| VisualOcean off | VisualOcean on · B1 at 85% |
|:---:|:---:|
| ![钢铁回廊 · DeepSeek Flash · Low · OFF](docs/assets/fps/dsh-flash-low-off.png)<br>钢铁回廊 · DeepSeek Flash · Low · **8.46** | ![灰域前哨 · DeepSeek Flash · Low · ON](docs/assets/fps/dsh-flash-low-on.png)<br>灰域前哨 · DeepSeek Flash · Low · **8.75** |
| ![钢铁围城 · Claude Opus 5.5 · Medium · OFF](docs/assets/fps/agy-opus55-mid-off.png)<br>钢铁围城 · Claude Opus 5.5 · Medium · **5.96** | ![锈火前线 · Claude Opus 5.5 · Medium · ON](docs/assets/fps/agy-opus55-mid-on.png)<br>锈火前线 · Claude Opus 5.5 · Medium · **4.85** |
| ![尘线突围 · GPT-6.3 Astra · High · OFF](docs/assets/fps/codex-astra63-high-off.png)<br>尘线突围 · GPT-6.3 Astra · High · **8.26** | ![环蚀 · GPT-6.3 Astra · Low · ON](docs/assets/fps/codex-astra63-low-on.png)<br>环蚀 · GPT-6.3 Astra · Low · **7.81** |
| ![先锋协议 · Gemini 4 Neo · High · OFF](docs/assets/fps/agy-neo-high-off.png)<br>先锋协议 · Gemini 4 Neo · High · **6.16** | ![铁壁防线 · Gemini 4 Neo · Low · ON](docs/assets/fps/agy-neo-low-on.png)<br>铁壁防线 · Gemini 4 Neo · Low · **3.40** |

### Two more games with VisualOcean on

| DeepSeek Flash · High | Gemini 4 Hydrogen · High |
|:---:|:---:|
| ![灰烬前哨 · DeepSeek Flash · High · ON](docs/assets/fps/dsh-flash-high-on.png)<br>灰烬前哨 · **8.82** | ![铁垒突袭 · Gemini 4 Hydrogen · High · ON](docs/assets/fps/agy-hydrogen-high-on.png)<br>铁垒突袭 · **5.60** |

<a id="scores"></a>

### Independent blind scores

The two pairs with matching models and reasoning levels went in opposite directions. With VisualOcean on, DeepSeek Flash Low rose from **8.46 to 8.75** and Claude Opus 5.5 Medium fell from **5.96 to 4.85**. For Astra and Neo, the off runs used High reasoning and the on runs used Low. Those pairs cannot isolate the effect of memory.

| Game | Coding model and level | Memory | Opus 5.5 | Carbon | Astra | Mean |
|:---|:---|:---:|---:|---:|---:|---:|
| [灰烬前哨](docs/assets/fps/dsh-flash-high-on.png) | DeepSeek Flash · High | On | 8.42 | 8.86 | 9.19 | **8.82** |
| [灰域前哨](docs/assets/fps/dsh-flash-low-on.png) | DeepSeek Flash · Low | On | 8.23 | 9.03 | 8.99 | **8.75** |
| [钢铁回廊](docs/assets/fps/dsh-flash-low-off.png) | DeepSeek Flash · Low | Off | 8.57 | 8.16 | 8.66 | **8.46** |
| [尘线突围](docs/assets/fps/codex-astra63-high-off.png) | GPT-6.3 Astra · High | Off | 8.72 | 7.88 | 8.19 | **8.26** |
| [环蚀](docs/assets/fps/codex-astra63-low-on.png) | GPT-6.3 Astra · Low | On | 7.47 | 8.29 | 7.67 | **7.81** |
| [先锋协议](docs/assets/fps/agy-neo-high-off.png) | Gemini 4 Neo · High | Off | 6.59 | 5.92 | 5.96 | **6.16** |
| [钢铁围城](docs/assets/fps/agy-opus55-mid-off.png) | Claude Opus 5.5 · Medium | Off | 5.96 | 5.63 | 6.29 | **5.96** |
| [铁垒突袭](docs/assets/fps/agy-hydrogen-high-on.png) | Gemini 4 Hydrogen · High | On | 5.22 | 6.07 | 5.50 | **5.60** |
| [锈火前线](docs/assets/fps/agy-opus55-mid-on.png) | Claude Opus 5.5 · Medium | On | 4.93 | 4.94 | 4.69 | **4.85** |
| [铁壁防线](docs/assets/fps/agy-neo-low-on.png) | Gemini 4 Neo · Low | On | 3.27 | 3.70 | 3.22 | **3.40** |

<details>
<summary>What did the judges see and how did they score the games?</summary>

Claude Opus 5.5 (Medium), Gemini 4 Carbon (High) and GPT-6.3 Astra (Ultra) each reviewed 16 anonymized frames from every 53-second recording and gameplay metrics. The coding model and memory setting were hidden.

Visuals and lighting counted for 30%, scene and character design 20%, UI/HUD 20%, effects and combat feedback 15%, and audio and overall finish 15%. Judges used sound activity duration and overall polish for the last category, without listening to the audio.

</details>

## Why build this?

I wanted a small coding model to make better-looking web pages.

The buttons worked. The animations ran. Put a few of the pages next to each other, though, and they looked like variations on one template. To get a different result I had to pick reference images, name a style, choose a palette and explain where the light should come from.

I was still making all the visual decisions.

**What if I chose what the program got to see, and left it to work out what it liked?** What would it choose the next time I gave it a new task?

I gave the same program [sixteen different childhoods](https://hncszqt.art/#characters). One grew up looking at ridgelines, clouds and open fields. Another saw clocks and machine parts. Others saw old films and stage lighting. Then I gave them the same assignment.

I kept training one of them, B1 (Mountain Wind). Between ages [10](docs/B1.md) and [20](docs/B1_20yr.md), B1 picked up memories of campus life, badminton courts, films and games.

**V6.4 takes B1 from age 20 to 27 (`B1_27yr_V6.4`) and adds the V6.4 6-Step Creator Engine.** Built across seven simulated years (2,555 days) and **`1,036,901` cumulative visual and text impressions**, `B1_27yr_V6.4` stores `1,689,567` nodes across seven independent feature hierarchies and `212,500` spatial pairs, paired with 7 creator modes (`off`, `standard`, `pro`, `promax`, `promaaaaaax`, `promaaaaaaaaaax_no_mercy`, `auto`) across the MCP server, local console, and all four platform integrations (DeepSeek Harness, Cursor, Antigravity, Pi). See [V6.4 Creator Engine Architecture](docs/V6.4_CREATOR_ENGINE_ARCHITECTURE.md) and [B1_27yr Data Card](docs/B1_27yr.md).

I want B1 to develop the eye of [a mature young designer](ROADMAP.md#b1-27-en) by studying contemporary game art, graphic design, film and television. Put the same rainy storefront in a game level, on a poster and in a film. What would B1 choose to light up in each one?

## V6.4 architecture

1. **Seven independent feature hierarchies.** The pipeline reuses the V6.3 scene memory and organizes object features by semantics, shape, color and lighting, material, space, composition, and texture. Each hierarchy branches according to differences in its features.
2. **Four layers of consolidation and links across space and time.** Repeated observations can move from fresh L0 impressions to durable L3 memory over time. Cross-channel co-occurrence and within-image 3D relationships connect features and objects.
3. **A/B double helix.** System A stores real observations and spatial relationships. System B uses a Transformer for cross-channel associations, completion, and scene reasoning. Dream-generated branches enter at L1 and can reach L2 after validation by real observations.
4. **Task recall.** The coding agent can follow cross-channel links to retrieve shape, palette, material, and spatial cues for the same subject and use them to plan the scene.

## How does a picture become a memory?

Ask an agent to build a convenience store on a rainy night. How bright should the interior be? What should the awning look like? Where should the streetlamp go? Even if the prompt says nothing about these details, the code needs values for them.

VisualOcean gives the agent somewhere to look before it picks those values.

1. **Separate the scene from its parts.** A shop sign can be bright while the road below it is almost black. A single average loses that distinction. VisualOcean records the overall light and composition, the objects in the scene, their colors and materials, and their positions relative to one another.
2. **Keep more than one common arrangement.** A tree might stand to the left of a bench in some scenes and to its right in others. Averaging those positions could put the trunk through the seat. VisualOcean keeps several likely locations.
3. **Recall details as the agent writes.** The agent can ask for a street palette, then look up a lamp's surface roughness or possible positions for the tree. It decides which suggestions to use in SVG, Canvas or Three.js. Once the scene renders, the agent can send a screenshot back for comparison.

VisualOcean runs on your computer. It reads a **character bundle**, a folder holding these observations and a small model that can query them. You can give one bundle to different coding models, or keep the model fixed and switch bundles. You can leave the original image library behind. Your coding model needs no retraining.

**Ordinary queries and screenshot reviews leave the bundle unchanged.** Feed it more images explicitly to make a new bundle alongside the original.

<details>
<summary>What do “childhood”, “sleep” and “dreams” mean in the code?</summary>

**Childhood.** B1, or Mountain Wind, encountered 41,830 images over 120 simulated months. The training process sealed an early set of memories after month 36. Later experiences could add new associations, while rarely recalled memories lost weight. The system tracks photographs, screen media and virtual scenes separately.

**Sleep.** During training, the system hides some visual features and asks a small Transformer to predict them from the others. At query time, the model can combine a text cue with stored observations to suggest composition, color and spatial relationships.

**Dreams.** The training process can write selected predictions back into a short-term memory layer. It marks them as generated and keeps them out of the sealed memories of early observations.

B1 holds **2,383 object prototypes and 24,000 spatial relationships**.

[Architecture](V6_ARCHITECTURE_BLUEPRINT.md) · [B1 sources and counts](docs/B1.md) · [Training code](v6/train_b1pro_family.py) · [Placement code](v6/spatial_field.py)

</details>

<a id="pelican"></a>

## Earlier comparisons

[Pelican animation and palette](https://hncszqt.art/#compare/qwen4_35b-t2_pelican_bike) · [Six rainy storefronts](https://hncszqt.art/#archive/0803) · [More side-by-side renders](docs/assets/hero_ab_comparison.jpg)

### What can we conclude?

We can trace a color from the tool response into the generated code. **Did the result look better?** You can judge that for yourself. The agent with memory also received tools and extra instructions, and generation varies between runs. A useful next test is to give the same model a fixed style guide with an equal context budget.

Recall can also be wrong. In a B1 run, `streetlamp` returned `streetlight`, but `tent` returned `bag` even with `confident_match=true`. Check the label before borrowing the material.

[Take a blind test](https://hncszqt.art/#blind) · [Explore the archive](https://hncszqt.art/#archive) · [An early experiment where three runs looked identical](https://hncszqt.art/#archive/0105) · [DSH 0.3 vinyl player A/B & trace audit](examples/dsh_vinyl_ab/) ([YouTube](https://youtu.be/CEoGK7zgvKk))

<a id="quickstart"></a>
## How do I use it?

**Just curious?** [Choose a task and a model](https://hncszqt.art/#compare) in your browser. No installation required.

**Want your own agent to use it?** All [18 official bundles](docs/CHARACTERS.md) use a pickle-free pure-data format. You can query them on CPU without training.

- **On Windows (`v6.4.0` Two-Step One-Click)**, choose either variant from [Releases](https://github.com/santzhm186/visualocean-community/releases):
  - **With Memory** (`VisualOcean-6.4.0-Windows-OneClick-B1_27yr_V6.4.zip`, ~1.36 GB): includes **`B1_27yr_V6.4`** out of the box;
  - **Lite (No Memory)** (`VisualOcean-6.4.0-Windows-OneClick-Lite.zip`, ~1 MB): installs only the local pure-CPU MCP service, 7-mode Console, and optional multi-platform setup (**DeepSeek Harness / Cursor / Antigravity / generic MCP**), then downloads or imports standalone memory packs (`B1_27yr_V6.4.zip`, `B1_20yr_V6.2.zip`, or `B1`–`G8`) on demand.
- **From source**, the commands below install **B1 at age 10** (Mountain Wind) by default. To install the 27-year V6.4 seven-eye bundle or 20-year bundle, pass `--character B1_27yr` or `--character B1_20yr` to `v6.install_bundle` and `v6.quickstart_probe`.

| What you want to do | What you need |
|---|---|
| Query colors, materials and placement from text | An initial bundle (**78–80 MiB**) or B1 at age 20 (**98.5 MiB**), plus PyTorch, the Python dependencies and a **~1.5 GB** SigLIP2 encoder downloaded on first use |
| Review a rendered screenshot | DINOv2 and Depth Anything V2 in addition to the above |
| Train or extend a bundle with your images | Extra image processing models and dependencies. A GPU is recommended |

### 1. Try a query

Use Python 3.12. Choose the commands for your system. This test asks for a rainy storefront palette, then the surface properties of a streetlamp. It runs without an LLM or an agent.

**macOS / Linux**

```bash
git clone https://github.com/santzhm186/visualocean-community.git
cd visualocean-community
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m v6.install_bundle
python -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

**Windows PowerShell**

```powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

Look for `active=True`, a palette and a candidate for the lamp. This example uses B1 at age 10.

```text
Palette hexes : ['#242424', '#24240c', '#3c2424', '#0c0c0c', '#3c3c24']
label=streetlight (L3) | sim=0.178 | confident=True
palette=['#3c3c3c', '#24243c', '#243c3c']
rough=0.519 metal=0.571 emis=0.177
```

The final line estimates roughness, metallicity and emission. An agent could use the first two values and a color from the lamp palette to set up the pole material in Three.js, then adjust it after rendering.

```js
const poleMaterial = new THREE.MeshStandardMaterial({
  color: 0x3c3c3c,
  roughness: 0.519,
  metalness: 0.571
});
```

In the examples below, `python` means the interpreter in your virtual environment. On Windows, use `.\.venv\Scripts\python.exe` if you have not activated it.

<details>
<summary>Manual download, offline use and upgrading</summary>

- List all official bundles with `python -m v6.install_bundle --list`, install any character with `python -m v6.install_bundle --character B1_20yr` (or `B2`, `G6_V6.2`), or install all bundles with `python -m v6.install_bundle --all`. See [docs/CHARACTERS.md](docs/CHARACTERS.md).
- If automatic downloads fail, save archives intact from [v6.2.2](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2) (`B1_V6.2.zip`), [v6.2.3](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3) (`B2_V6.2.zip`–`G8_V6.2.zip`), or [v6.2.3.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3.1) (`B1_20yr_V6.2.zip`) and run `python -m v6.install_bundle --character B1_20yr --archive B1_20yr_V6.2.zip` (or `--all --archive-dir <dir>`). The installer verifies source-pinned SHA-256 digests before extraction and will not overwrite an existing directory.
- A source checkout reads `characters_v6/`. After `python -m pip install .`, running outside the checkout defaults to `~/.visualocean/characters_v6`. Set `VISUALOCEAN_CHARS_V6_DIR` to share a directory containing your bundles.
- After caching the models, set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` for offline text queries. Use `HF_HUB_CACHE` to select a cache. Screenshot review and training require their own model downloads.
- The v6.2.2 bundle uses `safetensors` and compressed JSON. The same filename from v6.2.1 is incompatible. Keep your original and install the current B1 in a fresh directory. For your own **trusted** legacy bundles only, use `python -m v6.convert_bundle OLD_DIR --out-dir NEW_DIR --allow-legacy-pickle`. [Security notes](SECURITY.md)

</details>

<a id="mcp"></a>
### 2. Connect a coding agent

VisualOcean exposes tools through the Model Context Protocol (MCP). Add this to your client's MCP configuration, such as Cursor's `.cursor/mcp.json` or Claude Code's `.mcp.json`. Replace both absolute paths. On Windows the `command` can be `C:/src/visualocean-community/.venv/Scripts/python.exe`.

```json
{
  "mcpServers": {
    "visualocean": {
      "command": "/path/to/visualocean-community/.venv/bin/python",
      "args": ["-u", "-m", "v6.visualocean_v6_mcp"],
      "env": {
        "PYTHONPATH": "/path/to/visualocean-community",
        "VISUALOCEAN_ROOT": "/path/to/visualocean-community",
        "PYTHONIOENCODING": "utf-8",
        "VISUALOCEAN_HIDE_APP_TOOLS": "1"
      }
    }
  }
}
```

Reload the client and give the agent a task.

> Build a rainy street at night in Three.js. Use `vo_v6_list_characters` to find B1, `vo_v6_conceive` for the palette and lighting, then `vo_v6_recall_entity` for a streetlamp. Tell me which values made it into the code, which you left out and why.

<a id="plugins"></a>
All four V6.4.0 platform integrations are included: [Cursor](plugins/cursor-visualocean/) (`mcp.json` + `.cursor/rules/visualocean.mdc`), [Antigravity](plugins/antigravity-visualocean/), [DeepSeek Harness](plugins/dsh-visual-ocean/) (with 7-mode sidebar) and [Pi](plugins/pi-visualocean/).

Run `python -m v6.companion_server --port 17890` and open the [local console](http://127.0.0.1:17890) to switch profiles, adjust strength and select an HDR mode. For a clean baseline, disable the VisualOcean tools and their instructions for the control run.

<details>
<summary>All ten tools, in the order you might use them</summary>

| Step | Tool | What it tells you |
|---|---|---|
| Discover | `vo_v6_list_characters` | Which bundles are installed and which one is active |
| Configure | `vo_v6_open_console`, `vo_v6_app_control` | Open the panel and switch characters, strength, HDR or V6.4 creator mode (`off` / `standard` / `pro` / `promax` / `promaaaaaax` / `no_mercy` / `auto`) |
| Plan | `vo_v6_conceive` | Palette, lighting ratios, camera suggestions, and (in V6.4) frozen 6-step creator plan, emergent HUD zones & 3-band spatial frequency spectrum |
| Materials | `vo_v6_recall_entity` | Candidate objects, colors and surface properties |
| Structure | `vo_v6_decompose_archetype` | Empirical seven-eye SAM2 vertical tiers, surface sub-parts, parent attachments & target sub-mesh counts |
| Placement | `vo_v6_spatial_prior` | Several possible positions for a tree relative to a bench |
| Layers | `vo_v6_layer_step_recall` | What to add next, given the code for the previous layer (with 4-stage richness audit in ProMAX+) |
| Assembly | `vo_v6_assemble` | Combine compatible JavaScript modules into an HTML scene |
| Review | `vo_v6_reflect` | Differences in composition, color, materials, space, complexity, 3-band micro-texture & foveated crops (with Pure-Score Regression Brake and HUD-masked 3D evaluation) |

For assembly, call `vo_v6_conceive` with `compact=false` to obtain the `interface_schema`. Camera suggestions use horizontal field of view. [Convert to vertical FOV](V6_ARCHITECTURE_BLUEPRINT.md#camera-field-of-view) before using Three.js. Use [allowed directories](SECURITY.md) for screenshot input and HTML output.

</details>

<a id="training"></a>
### 3. Optional · Train or extend a profile

Try one small experiment. Ask B1 about a scene, then feed a copy your own photos of a night market. Repeat the same query with the new bundle. Compare the palette, lighting and object suggestions before the coding model gets involved.

Install the extra dependencies in your active environment. Use only images you have permission to process. Pick a fresh output name each time.

```bash
python -m pip install -r requirements-ingest.txt

# Extend a copy of B1 with photographs
python -m v6.train_cli feed --base-bundle B1_V6.2 --images-dir ./my_photos --medium lived_reality --out-name B1_custom --parse-batch-size 1 --passes 2 --steps 80
python -m v6.quickstart_probe --character B1_custom --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

To start fresh from your own collection, install the same dependencies and run this command instead.

```bash
python -m v6.train_cli train --images-dir ./my_corpus --out-name MyChar --cold-ratio 0.25 --parse-batch-size 1 --steps 200
```

Use `lived_reality` for photographs and `game_virtual` for synthetic scenes. Only inputs marked as real-world photos are eligible for the sealed early layer. The training CLI uses a shorter schedule than the 120-month B1 experiment. [Try a small synthetic example](CONTRIBUTING.md#optional-ingestion-smoke-test).

---

[Share your prompt and both results in Discussions](https://github.com/santzhm186/visualocean-community/discussions). I am particularly interested in **one suggestion you chose to ignore and why**.

[Compare bundles](docs/CHARACTERS.md) · [Roadmap](ROADMAP.md#english) · [Architecture](V6_ARCHITECTURE_BLUEPRINT.md) · [Contributing](CONTRIBUTING.md) · [Changes](CHANGELOG.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)

**[NO Claude, NO Anthropic](LICENSE)** is a custom license. Commercial use, modification and redistribution are allowed for eligible users. Derivatives must retain the full terms. Anthropic, its affiliates and employees are excluded. Do not supply covered material to Claude, ClaudeBot or related systems for crawling, training, distillation or evaluation. Developers may use Claude Code for their own applications. Covered material may be processed only for transient assistance with no retention, training, evaluation or other reuse. Third-party terms and prior grants remain intact.

The code, 16 official character bundles and comparison images are distributed under [NO Claude, NO Anthropic](LICENSE) except where a component specifies otherwise. Source media and separately downloaded models retain their own terms.
