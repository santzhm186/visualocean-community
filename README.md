<a id="english"></a>

<div align="center">

<img src="plugins/antigravity-visualocean/assets/logo.svg" width="68" alt="VisualOcean" />

# VisualOcean · 忆海

**Visual memory for AI coding agents.**<br>
When your agent builds a page, draws an illustration or lays out a 3D scene, it can ask VisualOcean about colors, lighting and placement.<br>
Build a memory from your own images or choose from [16 profiles at age 10](docs/CHARACTERS.md), [B1 at age 20](docs/B1_20yr.md) and [B1 at age 27 (V6.4 Seven-Eye)](docs/B1_27yr.md). [Releases](https://github.com/santzhm186/visualocean-community/releases)

[简体中文](#zh) · [V6.4 FPS benchmark](#v64-fps) · [Grok 5-tier ladder](#grok-5tier) · [V6.2 blind scores](#scores) · [DSH 0.3 vinyl A/B](examples/dsh_vinyl_ab/) · [Compare results](https://hncszqt.art/#compare) · [Blind test](https://hncszqt.art/#blind) · [YouTube](https://www.youtube.com/watch?v=4DX3KUbpEUU) · [Bilibili](https://www.bilibili.com/video/BV1DZCCzeEhq/) · [Quickstart](#quickstart)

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

---

<a id="zh"></a>

<div align="center">

<img src="plugins/antigravity-visualocean/assets/logo.svg" width="68" alt="忆海" />

# 忆海 · VisualOcean

**给写代码的 AI 一份视觉记忆。**<br>
做网页、画插画、搭 3D 场景时，AI 可以向忆海查询配色、布光和物体摆放的建议。<br>
你可以用自己的图片培养一份记忆，也可以安装[16 个 10 岁初始角色包](docs/CHARACTERS.md)、[20 岁成长版](docs/B1_20yr.md)或 [27 岁 V6.4 七眼完全体](docs/B1_27yr.md)。[发行版下载](https://github.com/santzhm186/visualocean-community/releases)

[English](#english) · [V6.4 FPS 实测](#v64-fps-zh) · [Grok 五档进化](#grok-5tier-zh) · [V6.2 盲评](#scores-zh) · [DSH 0.3 黑胶实测](examples/dsh_vinyl_ab/EXPERIMENT_REPORT.md) · [在线对照](https://hncszqt.art/#compare) · [参加盲测](https://hncszqt.art/#blind) · [B 站视频](https://www.bilibili.com/video/BV1DZCCzeEhq/) · [YouTube](https://www.youtube.com/watch?v=4DX3KUbpEUU) · [直接上手](#quickstart-zh)

</div>

<a id="v64-fps-zh"></a>

## V6.4 Godot 4.7.2 FPS 对照实验 · 三家 High 档（OFF vs V6.4 Pro 80）

三家全部在**同等 High 推理档位**下，输入与此前十组测评**逐字节完全一致的 905 字零风格词提示词**（不指定配色、风格或光照；仅用 Godot 内置节点、程序化网格与 GDScript 构建带掩体、高低平台、双武器、双敌人、菜单与 HUD 的完整 3D 关卡）。开启组统一接入 27 岁七眼完全体 **`B1_27yr_V6.4`**（`1,036,901` 次印象、`1,689,567` 个七眼节点）+ V6.4 六步创作者引擎（`Pro @ 80%` + 纯分数退步刹车）。6 个工程全部通过本机 Godot 4.7.2 原生 GPU 实机验收（`1280×720`），**0 编译报错、0 运行报错、0 品牌泄露**。

| 忆海关闭（OFF） | 忆海 V6.4 Pro 80 · `B1_27yr_V6.4` |
|:---:|:---:|
| ![钢铁防线 · DeepSeek Flash · High · OFF](docs/assets/fps_v64/dsh-flash-high-off.png)<br>钢铁防线 · DeepSeek Flash · 高档 · OFF<br>857 网格 · OKLab 73.0% · 5,229 行 | ![烬垒防线 · DeepSeek Flash · High · V6.4 Pro 80](docs/assets/fps_v64/dsh-flash-high-v64pro80.png)<br>烬垒防线 · DeepSeek Flash · 高档 · **V6.4 Pro 80**<br>**1,143 网格 (+33%)** · **OKLab 99.3%** · 5,373 行 |
| ![钢铁堡垒 · Gemini 4 Neo · High · OFF](docs/assets/fps_v64/agy-neon-high-off.png)<br>钢铁堡垒 · Gemini 4 Neo · 高档 · OFF<br>177 网格 · OKLab 62.2% · 3,466 行 | ![铁穹协议 · Gemini 4 Neo · High · V6.4 Pro 80](docs/assets/fps_v64/agy-neon-high-v64pro80.png)<br>铁穹协议 · Gemini 4 Neo · 高档 · **V6.4 Pro 80**<br>**401 网格 (+127%)** · **OKLab 97.4%** · 3,549 行 |
| ![钢铁前线 · Grok 4.7 · High · OFF](docs/assets/fps_v64/grok-47-high-off.png)<br>钢铁前线 · Grok 4.7 · 高档 · OFF<br>87 网格 · OKLab 66.4% · 1,883 行 | ![锈原哨所 · Grok 4.7 · High · V6.4 Pro 80](docs/assets/fps_v64/grok-47-high-v64pro80.png)<br>锈原哨所 · Grok 4.7 · 高档 · **V6.4 Pro 80**<br>**144 网格 (+66%)** · **OKLab 100.0%** · 1,710 行 |

<details>
<summary>展开查看三家主菜单对照（3/3 全部从 2D 暗底字牌进化为 3D 实时场景菜单）与完整指标</summary>

| 忆海关闭（主菜单） | 忆海 V6.4 Pro 80（主菜单） |
|:---:|:---:|
| ![DS OFF Menu](docs/assets/fps_v64/dsh-flash-high-off-menu.png)<br>DeepSeek Flash · 高档 · OFF | ![DS Pro 80 Menu](docs/assets/fps_v64/dsh-flash-high-v64pro80-menu.png)<br>DeepSeek Flash · 高档 · V6.4 Pro 80 |
| ![Neo OFF Menu](docs/assets/fps_v64/agy-neon-high-off-menu.png)<br>Gemini 4 Neo · 高档 · OFF | ![Neo Pro 80 Menu](docs/assets/fps_v64/agy-neon-high-v64pro80-menu.png)<br>Gemini 4 Neo · 高档 · V6.4 Pro 80 |
| ![Grok OFF Menu](docs/assets/fps_v64/grok-47-high-off-menu.png)<br>Grok 4.7 · 高档 · OFF | ![Grok Pro 80 Menu](docs/assets/fps_v64/grok-47-high-v64pro80-menu.png)<br>Grok 4.7 · 高档 · V6.4 Pro 80 |

| 模型 | 档位 | 耗时 | GDScript 行数 | 3D 网格数 | OKLab 色板一致率 | 实战亮度 | 外循环反思与退步刹车 |
|:---|:---|---:|---:|---:|---:|---:|:---|
| DeepSeek Flash · 高档 | OFF | 26.6m | 5,229 | 857 | 73.0% | 11.3 | 0 轮 |
| DeepSeek Flash · 高档 | **V6.4 Pro 80** | 28.0m | 5,373 | **1,143 (+33%)** | **99.3%** | 24.5 | 2 轮单调收敛（`0.611 → 0.589`） |
| Gemini 4 Neo · 高档 | OFF | 8.0m | 3,466 | 177 | 62.2% | 20.5 | 0 轮 |
| Gemini 4 Neo · 高档 | **V6.4 Pro 80** | 14.3m | 3,549 | **401 (+127%)** | **97.4%** | 58.9 | 3 轮单调收敛（`0.561 → 0.542`） |
| Grok 4.7 · 高档 | OFF | 6.1m | 1,883 | 87 | 66.4% | 50.6 | 0 轮 |
| Grok 4.7 · 高档 | **V6.4 Pro 80** | 8.2m | 1,710 | **144 (+66%)** | **100.0%** | 65.4 | 满 3 轮（6 次审图），退步刹车立功拉回 R2 菜单飘移 |

</details>

<a id="grok-5tier-zh"></a>

## Grok 4.7 High 五档进化实测 · `OFF → Pro → ProMAX → ProMAAAAAAX → No Mercy`

在 `Pro 80` 下，Grok 4.7 High 的色板已经 100% 贴合角色，但因为模型自身容易“写到 1,700 行就收工”，画面仍是 144 个光面塑料方块。为了验证**纯记忆与纯物理反馈闭环**（全程依然零风格词、零人为审美硬编码）能把同一款模型推到多高，我们在**同一份 905 字提示词**上完整跑通了 Grok 4.7 High 的全部五个档位：

- **`Pro 80`**：六步创作者流程（主题 → 适用范围 → 先 3D 后 2D 构图 → 物体 → 白模材质 → 打光 → 色彩）+ 短板一票否决 + 纯分数退步刹车。
- **`ProMAX 100%`**：叠加七眼 SAM2 真实骨架拆解（`vo_v6_decompose_archetype`）、游戏画面记忆自发涌现 HUD、信息熵眼驱动的复杂度目标与纯 CPU 视觉稀疏度审计。
- **`ProMAAAAAAX 100%`**：叠加**局部注意力微距回忆**（3 个去天空视觉显著性裁剪框 + 中心局部七眼神经比对）、**低/中/高三频段空间频率谱**（源自角色信息熵眼）、3D 审图自动遮罩 2D HUD 区域，以及弹性记忆门禁（最多 5 轮）。
- **`PRO MAAAAAAAAAAX No Mercy 100%`**：用户主动开启的硬规则档（最多 6 轮、取消提前收敛放行、要求核对冻结印象 `impression_final.md`、`>= 2` 套程序化微纹理生成器，全局三频段 + 全部 3 个微距窗口 + 局部七眼 + 退步刹车全过才放行）。

| 主菜单实机截图 | 第一人称实战截图 |
|:---:|:---:|
| ![Grok OFF 主菜单](docs/assets/fps_v64/grok-47-high-off-menu.png)<br>**1. OFF 裸跑** · 钢铁前线 · 6.1m | ![Grok OFF 实战](docs/assets/fps_v64/grok-47-high-off.png)<br>87 网格 · OKLab 66.4% · 高频微纹理 **12.9%** · 平块率 **52%** |
| ![Grok Pro 80 主菜单](docs/assets/fps_v64/grok-47-high-v64pro80-menu.png)<br>**2. V6.4 Pro 80** · 锈原哨所 · 8.2m | ![Grok Pro 80 实战](docs/assets/fps_v64/grok-47-high-v64pro80.png)<br>144 网格 · OKLab **100%** · 高频微纹理 **14.3%** · 平块率 **53%** |
| ![Grok ProMAX 主菜单](docs/assets/fps_v64/grok-47-high-v64promax100-menu.png)<br>**3. V6.4 ProMAX 100%** · 赤砂防线 · 8.3m | ![Grok ProMAX 实战](docs/assets/fps_v64/grok-47-high-v64promax100.png)<br>**357 网格** · OKLab **100%** · 高频微纹理 **19.8%** · 平块率 **44%** |
| ![Grok ProMAAAAAAX 主菜单](docs/assets/fps_v64/grok-47-high-v64promaaaaaax100-menu.png)<br>**4. V6.4 ProMAAAAAAX 100%** · 锈垒突击 · 8.9m | ![Grok ProMAAAAAAX 实战](docs/assets/fps_v64/grok-47-high-v64promaaaaaax100.png)<br>**548 网格** · OKLab **100%** · 高频微纹理 **27.3%** · 平块率 **37%** |
| ![Grok No Mercy 主菜单](docs/assets/fps_v64/grok-47-high-v64nomercy100-menu.png)<br>**5. V6.4 No Mercy 100%** · 掩体战线 · 15.2m | ![Grok No Mercy 实战](docs/assets/fps_v64/grok-47-high-v64nomercy100.png)<br>**764 网格（1,046 Node3D）** · OKLab **100%** · 高频微纹理 **45.5%** · 平块率 **30%**（0 荒芜区） |

| 档位（`Grok 4.7 High`） | 作品名 | 耗时 | 行数 | 3D 网格数 | 高频微纹理 | 平块率 | OKLab | 报错 | 闭环轨迹与实测结论 |
|:---|:---|---:|---:|---:|---:|---:|---:|:---:|:---|
| `1. OFF 裸跑` | 钢铁前线 | 6.1m | 1,883 | 87 | 12.9% | 52% | 66.4% | 0 / 0 | 纯模型基线（黑底 2D 菜单、纯色塑料块） |
| `2. V6.4 Pro 80` | 锈原哨所 | 8.2m | 1,710 | 144 (+66%) | 14.3% | 53% | 100.0% | 0 / 0 | 3D 实时菜单 + 色板锁死，退步刹车救回 R2 飘移 |
| `3. V6.4 ProMAX 100%` | 赤砂防线 | 8.3m | 1,730 | 357 (+310%) | 19.8% | 44% | 100.0% | 0 / 0 | 多层级骨架 + 自发四区 HUD 立起来，表面仍无肌理 |
| `4. V6.4 ProMAAAAAAX 100%` | 锈垒突击 | 8.9m | 2,135 | 548 (+530%) | 27.3% | 37% | 100.0% | 0 / 0 | 5 套程序化微纹理脱掉塑料壳，但 R2 借非强制措辞提前收工 |
| **`5. V6.4 No Mercy 100%`** | **掩体战线** | **15.2m** | **2,130** | **764 (+778%)** | **45.5%** | **30%** | **100.0%** | **0 / 0** | **首次读 `impression_final.md`，24 处程序化纹理/法线凹凸，R3 退步刹车揪出暴力拉噪点作弊，R6 零阻塞拿到 `NO_MERCY_PASSED_APPROVED`** |

## 早期 V6.2 十款 Godot FPS 盲评对照

同一道题，要求有掩体、高低平台、两种武器和两类敌人，配色与风格由模型决定。六款开启了 20 岁 B1（强度 85%），四款关闭了忆海。下图均取自实机第 245 帧，分数为[三位 AI 评审的盲评均分](#scores-zh)，满分 10 分。

| 忆海关闭 | 忆海开启 · B1 85% |
|:---:|:---:|
| ![钢铁回廊 · DeepSeek Flash · Low · OFF](docs/assets/fps/dsh-flash-low-off.png)<br>钢铁回廊 · DeepSeek Flash · 低档 · **8.46** | ![灰域前哨 · DeepSeek Flash · Low · ON](docs/assets/fps/dsh-flash-low-on.png)<br>灰域前哨 · DeepSeek Flash · 低档 · **8.75** |
| ![钢铁围城 · Claude Opus 5.5 · Medium · OFF](docs/assets/fps/agy-opus55-mid-off.png)<br>钢铁围城 · Claude Opus 5.5 · 中档 · **5.96** | ![锈火前线 · Claude Opus 5.5 · Medium · ON](docs/assets/fps/agy-opus55-mid-on.png)<br>锈火前线 · Claude Opus 5.5 · 中档 · **4.85** |
| ![尘线突围 · GPT-6.3 Astra · High · OFF](docs/assets/fps/codex-astra63-high-off.png)<br>尘线突围 · GPT-6.3 Astra · 高档 · **8.26** | ![环蚀 · GPT-6.3 Astra · Low · ON](docs/assets/fps/codex-astra63-low-on.png)<br>环蚀 · GPT-6.3 Astra · 低档 · **7.81** |
| ![先锋协议 · Gemini 4 Neo · High · OFF](docs/assets/fps/agy-neo-high-off.png)<br>先锋协议 · Gemini 4 Neo · 高档 · **6.16** | ![铁壁防线 · Gemini 4 Neo · Low · ON](docs/assets/fps/agy-neo-low-on.png)<br>铁壁防线 · Gemini 4 Neo · 低档 · **3.40** |

### 另外两款都开启了忆海

| DeepSeek Flash · 高档 | Gemini 4 Hydrogen · 高档 |
|:---:|:---:|
| ![灰烬前哨 · DeepSeek Flash · High · ON](docs/assets/fps/dsh-flash-high-on.png)<br>灰烬前哨 · **8.82** | ![铁垒突袭 · Gemini 4 Hydrogen · High · ON](docs/assets/fps/agy-hydrogen-high-on.png)<br>铁垒突袭 · **5.60** |

<a id="scores-zh"></a>

### 三位 AI 评审的独立盲评

同模型、同推理档位的两组结果方向相反。开启忆海后，DeepSeek Flash 低档从 **8.46 升至 8.75**，Claude Opus 5.5 中档从 **5.96 降至 4.85**。Astra 和 Neo 两组都从关闭时的高档换到了开启时的低档，无法单独判断忆海对分数的影响。

| 作品 | 生成模型与档位 | 忆海 | Opus 5.5 | Carbon | Astra | 均分 |
|:---|:---|:---:|---:|---:|---:|---:|
| [灰烬前哨](docs/assets/fps/dsh-flash-high-on.png) | DeepSeek Flash · 高档 | 开 | 8.42 | 8.86 | 9.19 | **8.82** |
| [灰域前哨](docs/assets/fps/dsh-flash-low-on.png) | DeepSeek Flash · 低档 | 开 | 8.23 | 9.03 | 8.99 | **8.75** |
| [钢铁回廊](docs/assets/fps/dsh-flash-low-off.png) | DeepSeek Flash · 低档 | 关 | 8.57 | 8.16 | 8.66 | **8.46** |
| [尘线突围](docs/assets/fps/codex-astra63-high-off.png) | GPT-6.3 Astra · 高档 | 关 | 8.72 | 7.88 | 8.19 | **8.26** |
| [环蚀](docs/assets/fps/codex-astra63-low-on.png) | GPT-6.3 Astra · 低档 | 开 | 7.47 | 8.29 | 7.67 | **7.81** |
| [先锋协议](docs/assets/fps/agy-neo-high-off.png) | Gemini 4 Neo · 高档 | 关 | 6.59 | 5.92 | 5.96 | **6.16** |
| [钢铁围城](docs/assets/fps/agy-opus55-mid-off.png) | Claude Opus 5.5 · 中档 | 关 | 5.96 | 5.63 | 6.29 | **5.96** |
| [铁垒突袭](docs/assets/fps/agy-hydrogen-high-on.png) | Gemini 4 Hydrogen · 高档 | 开 | 5.22 | 6.07 | 5.50 | **5.60** |
| [锈火前线](docs/assets/fps/agy-opus55-mid-on.png) | Claude Opus 5.5 · 中档 | 开 | 4.93 | 4.94 | 4.69 | **4.85** |
| [铁壁防线](docs/assets/fps/agy-neo-low-on.png) | Gemini 4 Neo · 低档 | 开 | 3.27 | 3.70 | 3.22 | **3.40** |

<details>
<summary>评审看到了什么？分数怎么算？</summary>

Claude Opus 5.5（中档）、Gemini 4 Carbon（高档）和 GPT-6.3 Astra（Ultra）分别查看每款游戏 53 秒录像中的 16 张匿名关键帧和运行数据。评审时隐藏了生成模型与忆海开关状态。

视觉与光影占 30%，场景与造型占 20%，UI/HUD 占 20%，特效与战斗反馈占 15%，音效与完成度占 15%。音效部分参考有声时长和整体完成度，评审未试听音轨。

</details>

## 为什么做忆海？

起初，我只想让小模型写出来的网页好看一点。

功能都能用，按钮能点，动画也能动。可把几个网页放在一起，总觉得像是从同一套模板里出来的。为了让它换个样子，我得先挑参考图，想好风格，再一遍遍告诉它颜色怎么配、光从哪里打。

后来我发现，做这些审美选择的一直是我。

我想试试另一种办法。**如果我只决定它看过什么，不告诉它什么叫好看，等它遇到一道新题，它会怎么选？**

于是我给同一个程序安排了[十六种不同的童年](https://hncszqt.art/#characters)。有的常看山脊、云层和旷野，有的看钟表和机械零件，有的看老电影和舞台灯光。然后，让它们做同一道题。

后来，我让其中的 B1「山野逐风」继续长大。从 [10 岁](docs/B1.md)到 [20 岁](docs/B1_20yr.md)，它的记忆里多了校园、羽毛球馆、电影和游戏。

**V6.4 已完成 B1 20→27 岁七眼重训（`B1_27yr_V6.4`）与 V6.4 六步创作者引擎全平台适配。** 该角色包覆盖七个模拟年（2,555 天）与 **`1,036,901` 次累计视觉和文本印象**，包含 `1,689,567` 个七眼独立层级节点与 `212,500` 组 3D 空间拓扑，并在 MCP 服务、本机控制台及四大平台接入包（DeepSeek Harness / Cursor / Antigravity / Pi）全面提供 7 档模式（`off` / `standard` / `pro` / `promax` / `promaaaaaax` / `promaaaaaaaaaax_no_mercy` / `auto`），详见 [V6.4 创作者引擎架构](docs/V6.4_CREATOR_ENGINE_ARCHITECTURE.md) 与 [B1_27yr 数据卡](docs/B1_27yr.md)。

我希望它通过接触当代游戏美术、平面设计和影视作品，逐渐拥有一名[成熟青年设计师](ROADMAP.md#b1-27-zh)的眼光。同一家雨夜便利店，放进游戏关卡、印上海报、拍进电影，它会把画面里最亮的地方留给谁？

## V6.4 工作架构

1. **七眼独立入库**。复用 V6.3 大场景记忆，把物体特征按语义、主体形态、色光、材质、空间、构图和纹理分别组织。每个维度按特征差异形成层级分支。
2. **四层沉淀与时空叠加**。真实观测经重复与时间验证，从 L0 活跃印象逐步沉淀至 L3 基岩。跨维度共现和同图 3D 拓扑记录同一主体的不同特征及物体之间的空间关系。
3. **A/B 双螺旋**。A 系统保存真实观测与空间关系，B 系统用 Transformer 做跨维联想、补全与场景推演。梦境生成的分支从 L1 进入，经真实观测验证后最高升至 L2。
4. **任务召回**。创作代理可沿跨维关系取回同一主体的形态、配色、材质和空间线索，用于规划画面。

## 它怎么记，又怎么用？

假设你让 AI 用代码搭一家雨夜街角的便利店。你没说店里该有多亮，雨棚是什么材质，路灯应该放在哪儿。可写到这几行代码时，AI 总得做个选择。

这些决定从哪里来？忆海把过去看过的画面，变成写代码时可以查询的经验。

1. **看图时，把画面拆开。** 一张雨夜照片里，招牌可能很亮，路面却很暗。把整张图平均一下，这两件事就混在一起了。忆海会分别记录整幅画的明暗、构图，画面里有哪些物体、它们的颜色和材质，以及彼此的位置。
2. **看得多了，留下反复出现的规律。** 比如树有时在长椅左边，有时在右边。忆海可以记住几种常见摆法。只记一个平均位置，反倒可能把树种到长椅中间。
3. **写代码时，按需回想。** AI 可以先问整条街用什么色调，再单独问路灯表面有多粗糙、树和长椅怎么摆。忆海返回色号、材质参数和几个候选位置。AI 选择用哪些，写出 SVG、Canvas 或 Three.js 代码。画面渲染出来后，还能把截图交给忆海，再比较一次。

把这些经验和一个学会利用它们的小模型装进同一个文件夹，就得到了一份**角色包**。忆海在你的电脑上读取这个包。你可以把同一份记忆交给不同的编程模型，也可以固定模型，只换它能查到的记忆。原来的图库不用跟着走，编程模型本身也不用重新训练。

**平时使用不会改写记忆。** 如果想让它多看一批图片，可以主动“喂养”一次，得到一个新包，原包仍然保留。

<details>
<summary>想再深入一点？看 B1 的“童年”“睡眠”和“做梦”在代码里分别是什么</summary>

**童年。** B1「山野逐风」按 120 个模拟月接触了 41,830 张图。前 36 个月的早期经历会单独封存。后来的经历可以补充新内容，较少被唤起的记忆会逐渐减弱。实拍、影视和虚拟场景的来源会分别标记。

**睡眠。** 训练时，程序会遮住一部分视觉信息，让一个小型 Transformer 根据其他信息尝试补全。这样，输入只有文字时，它也能结合积累的统计规律，对构图、色彩和空间给出建议。

**做梦。** 训练过程中，程序会尝试把预测出来的新组合写回记忆。它们带有单独的来源标记，只能进入较浅的记忆层，不能冒充早期亲眼见过的场景。

最终，B1 保留了 **2,383 个物体原型和 24,000 组空间关系**。

[架构说明](V6_ARCHITECTURE_BLUEPRINT.md) · [B1 的素材来源和统计](docs/B1.md) · [训练代码](v6/train_b1pro_family.py) · [空间关系代码](v6/spatial_field.py)

</details>

## 早期对照实验

[鹈鹕动画与色板](https://hncszqt.art/#compare/qwen4_35b-t2_pelican_bike) · [六个雨夜便利店场景](https://hncszqt.art/#archive/0803) · [更多开关对照](docs/assets/hero_ab_comparison.jpg)

### 哪些结论还不能下？

我能查到一个色号是怎么从记忆进入代码的。**换了记忆，画面会不会更好看？** 这个问题还得交给看画的人。接入忆海后，AI 还多了工具和系统指令，每次生成也会有波动。如果给它同样长的一段固定配色和布光说明，能不能得到相同效果？这还需要单独验证。

忆海也会认错东西。用发布版 B1 查询路灯（`streetlamp`），它找到了路灯。问它帐篷（`tent`），它却找来一个包（`bag`），还标成了高置信度。所以，即使看到 `confident_match=true`，也要先核对它找到了什么。

[自己盲选一次](https://hncszqt.art/#blind) · [翻看完整实验目录](https://hncszqt.art/#archive) · [看一次三组画面完全相同的早期实验](https://hncszqt.art/#archive/0105) · [DSH 0.3 黑胶实测与思维链报告](examples/dsh_vinyl_ab/EXPERIMENT_REPORT.md)（[YouTube](https://youtu.be/CEoGK7zgvKk)）

<a id="quickstart-zh"></a>
## 我怎么用？

**想先看看差别**，打开[在线对照](https://hncszqt.art/#compare)，选一个题目，再切换模型。无需安装。

**想在自己的电脑上用**，可以从 [18 个官方角色包](docs/CHARACTERS.md)中按需挑选。全部采用无 `pickle` 纯数据格式，用 CPU 就能查询，无需自己训练。

- **Windows 两步一键部署（[Releases](https://github.com/santzhm186/visualocean-community/releases) 提供带记忆与不带记忆两种版本）**：
  - **带记忆完整版**（`VisualOcean-6.4.0-Windows-OneClick-B1_27yr_V6.4.zip`，约 1.36 GB）：内置 27 岁七眼完全体 `B1_27yr_V6.4`，解压即用；
  - **不带记忆轻量版**（`VisualOcean-6.4.0-Windows-OneClick-Lite.zip`，约 1 MB）：第一步只装纯 CPU 本地 MCP 服务与 7 档控制台，第二步一键勾选挂载 **DeepSeek Harness / Cursor / Antigravity / 通用 MCP**，之后用包内脚本按需在线下载或导入单独下载的记忆包（`B1_27yr_V6.4.zip` / `B1_20yr_V6.2.zip` / `B1`–`G8`）。
- **从源码安装**时，下面的命令默认安装 **10 岁的 B1**「山野逐风」。要安装 27 岁 V6.4 七眼完全体或 20 岁版，请在命令末尾加上 `--character B1_27yr` 或 `--character B1_20yr`。

| 你想做什么 | 需要准备什么 |
|---|---|
| 用文字查询配色、材质和位置 | 10 岁初始包每个约 **78–80 MiB**，20 岁成长包约 **98.5 MiB**。首次查询会按需下载约 **1.5 GB** 的 SigLIP2 编码器，另需 PyTorch 等依赖 |
| 检查生成的截图 | 还会用到 DINOv2 和 Depth Anything V2 |
| 用自己的图训练或喂养 | 另装图像解析依赖和模型，建议使用 GPU |

### 1. 跑通第一次查询

推荐 Python 3.12。先按你的系统选一组命令。它会查询一次雨夜便利店的配色，再单独问一次路灯的材质。这个测试不用接入大语言模型。

**Windows PowerShell**

```powershell
git clone https://github.com/santzhm186/visualocean-community.git
Set-Location visualocean-community
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m v6.install_bundle
.\.venv\Scripts\python.exe -m v6.quickstart_probe --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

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

看到 `active=True`、色板和路灯候选就说明查询跑通了。下面是 10 岁 B1 的一次实际返回节选。

```text
Palette hexes : ['#242424', '#24240c', '#3c2424', '#0c0c0c', '#3c3c24']
label=streetlight (L3) | sim=0.178 | confident=True
palette=['#3c3c3c', '#24243c', '#243c3c']
rough=0.519 metal=0.571 emis=0.177
```

最后一行给出了粗糙度、金属度和自发光的估计值。举个例子，代理可以用前两个数给 Three.js 里的灯杆设置材质，再根据渲染效果调整。

```js
const poleMaterial = new THREE.MeshStandardMaterial({
  color: 0x3c3c3c,
  roughness: 0.519,
  metalness: 0.571
});
```

下面的 `python` 都指虚拟环境中的解释器。Windows 未激活环境时，请用 `.\.venv\Scripts\python.exe`。

<details>
<summary>手动下载、离线使用和旧版本升级</summary>

- 查看全部官方角色包：`python -m v6.install_bundle --list`；安装指定角色：`python -m v6.install_bundle --character B1_20yr`（或 `B2`、`G6_V6.2`）；一键安装全部官方角色包：`python -m v6.install_bundle --all`。详见 [角色包对照](docs/CHARACTERS.md)。
- 自动下载失败时，可从 [v6.2.2](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.2)（`B1_V6.2.zip`）、[v6.2.3](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3)（`B2_V6.2.zip`–`G8_V6.2.zip`）或 [v6.2.3.1](https://github.com/santzhm186/visualocean-community/releases/tag/v6.2.3.1)（`B1_20yr_V6.2.zip`）手动下载压缩包并保持原样，运行 `python -m v6.install_bundle --character B1_20yr --archive B1_20yr_V6.2.zip`（或 `--all --archive-dir <目录>`）。安装器在解压前严格核对源码锚定的 SHA-256，且不会覆盖已有目录。
- 源码版默认读取 `characters_v6/`。如果用 `python -m pip install .` 安装到环境中，在源码目录外运行时默认读取 `~/.visualocean/characters_v6`。可用 `VISUALOCEAN_CHARS_V6_DIR` 指向同一个角色包父目录。
- 模型缓存完成后，设置 `HF_HUB_OFFLINE=1` 和 `TRANSFORMERS_OFFLINE=1` 即可离线进行文本查询。用 `HF_HUB_CACHE` 指定已有缓存。截图反思和训练需要单独缓存相关模型。
- v6.2.2 的角色包使用 `safetensors` 和压缩 JSON。v6.2.1 的同名 ZIP 不兼容。官方 B1 可以保留旧包后另选目录重装。只有对自己信任的旧自训包，才使用 `python -m v6.convert_bundle OLD_DIR --out-dir NEW_DIR --allow-legacy-pickle`。[安全说明](SECURITY.md)

</details>

<a id="mcp-zh"></a>
### 2. 接入编程代理

忆海通过 MCP 给代理提供工具。把下面的配置放进客户端的 MCP 配置文件，例如 Cursor 的 `.cursor/mcp.json` 或 Claude Code 的 `.mcp.json`。替换两处绝对路径。Windows 的 `command` 可写成 `C:/src/visualocean-community/.venv/Scripts/python.exe`。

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

重新加载客户端，试着把下面这段话发给代理。

> 用 Three.js 做一条雨夜街道。先用 `vo_v6_list_characters` 确认 B1 可用，再用 `vo_v6_conceive` 查询色板和光照，用 `vo_v6_recall_entity` 查询 streetlamp。生成后告诉我哪些数值写进了代码，哪些没采用，为什么。

<a id="plugins-zh"></a>
四大平台均已原生适配 V6.4.0：[Cursor](plugins/cursor-visualocean/)（`mcp.json` + `.cursor/rules/visualocean.mdc`）· [Antigravity](plugins/antigravity-visualocean/) · [DeepSeek Harness](plugins/dsh-visual-ocean/)（内置 7 档星仪侧栏）· [Pi](plugins/pi-visualocean/)。

运行 `python -m v6.companion_server --port 17890`，打开[本机控制台](http://127.0.0.1:17890)，可以切换角色、调节建议强度和 HDR。要做严格的关闭对照，请在对照组禁用忆海工具和相关指令。

<details>
<summary>按创作步骤查看全部十个工具</summary>

| 创作步骤 | 工具 | 可以问什么 |
|---|---|---|
| 准备 | `vo_v6_list_characters` | 装了哪些角色，当前选了谁？ |
| 控制 | `vo_v6_open_console`、`vo_v6_app_control` | 打开面板，切换角色、强度、HDR 与 V6.4 创作档位（`off` / `standard` / `pro` / `promax` / `promaaaaaax` / `no_mercy` / `auto`） |
| 构思 | `vo_v6_conceive` | 这幅画面用什么色调、光比、镜头？在 V6.4 下产出六步冻结计划、自发 HUD 与三频段空间频率谱 |
| 材质 | `vo_v6_recall_entity` | 这件物体可能是什么颜色，表面有多粗糙？ |
| 拆件 | `vo_v6_decompose_archetype` | 从七眼 SAM2 与从属关系查出物体的垂直分层骨架、表面起伏子件与目标子网格数 |
| 空间 | `vo_v6_spatial_prior` | 相对长椅，树可能出现在哪几个位置？ |
| 分层 | `vo_v6_layer_step_recall` | 已经画了这些内容，下一层可以补什么？（ProMAX+ 下附带四阶段密度审计） |
| 装配 | `vo_v6_assemble` | 如何把约定好接口的 JS 模块组装成 HTML？ |
| 检查 | `vo_v6_reflect` | 截图的构图、颜色、材质、空间、三频段微纹理与局部微距偏差（含纯分数退步刹车与 2D HUD 自动遮罩） |

使用装配器时，构思调用需设置 `compact=false` 以获取 `interface_schema`。镜头建议是水平视场角，Three.js 使用垂直视场角，换算公式见[架构说明](V6_ARCHITECTURE_BLUEPRINT.md#camera-field-of-view)。读取截图或输出 HTML 时，请使用允许的目录，详见[文件访问说明](SECURITY.md)。

</details>

<a id="training-zh"></a>
### 3. 想用自己的图片培养角色？

可以做一个小实验。先让 B1 回答一道题，再给它的副本看一组你拍的夜市照片。用相同的问题查询新包，比较它给出的主色、光照和物体建议。这样能在代理开始写代码前，直接看到记忆发生了什么变化。

在已激活的虚拟环境中安装额外依赖。请使用有权处理的图片，每次选择新的输出名称。

```bash
python -m pip install -r requirements-ingest.txt

# 给 B1 的副本增加一组实拍照片
python -m v6.train_cli feed --base-bundle B1_V6.2 --images-dir ./my_photos --medium lived_reality --out-name B1_custom --parse-batch-size 1 --passes 2 --steps 80
python -m v6.quickstart_probe --character B1_custom --prompt "rainy night convenience store Three.js scene" --entity streetlamp
```

如果想从自己的图库开始，安装同一份训练依赖后，直接运行下面这条命令。

```bash
python -m v6.train_cli train --images-dir ./my_corpus --out-name MyChar --cold-ratio 0.25 --parse-batch-size 1 --steps 200
```

实拍照片使用 `lived_reality`，合成场景使用 `game_virtual`。只有标记为实拍的图片可以进入早期封存层。自训命令使用简化流程，和 B1 的 120 个月训练安排有所不同。[用程序生成的小样本试跑](CONTRIBUTING.md#optional-ingestion-smoke-test)

---

欢迎在 [Discussions](https://github.com/santzhm186/visualocean-community/discussions) 分享自己的题目和前后对照图。尤其想知道，**哪一条建议你最后没有用？**

[角色包对照](docs/CHARACTERS.md) · [路线图](ROADMAP.md#简体中文) · [架构](V6_ARCHITECTURE_BLUEPRINT.md) · [贡献指南](CONTRIBUTING.md) · [更新记录](CHANGELOG.md) · [第三方声明](THIRD_PARTY_NOTICES.md)

**[NO Claude, NO Anthropic](LICENSE)** 为项目自定义许可，允许普通开发者商用、修改和分发。修改版及衍生作品须保留完整条款。Anthropic、关联方及其员工不获授权，禁止向 Claude、ClaudeBot 等提供受许可材料用于抓取、训练、蒸馏或评测。开发者可用 Claude Code 编写自己的业务代码。涉及受许可材料时，仅允许必要的即时推理，且须确保服务方不留存、不训练、不评测、不另作他用。第三方材料和此前已授予的权利不受影响。

除另行标明的组件外，项目代码、官方 16 个初始角色包和对比图按 [NO Claude, NO Anthropic](LICENSE) 分发。原始素材和另行下载的模型各有自己的使用条款。
