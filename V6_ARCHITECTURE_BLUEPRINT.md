# VisualOcean 6.2.1 architecture

A character bundle stores scene summaries, entity prototypes and distributions of relative
positions. The MCP server combines those records with a text query. Source images are
needed for ingestion. Text queries use the bundle and a separate text encoder.

```mermaid
flowchart TD
    I[Authorized local images] --> A[Seven scene descriptors]
    I --> B[Entity masks, depth, normals and materials]
    A --> C[Scene memory]
    B --> D[Entity and spatial memory]
    C --> E[Portable bundle]
    D --> E
    T[Query transformer] --> E
    E --> R[CPU recall]
    Q[Prompt] --> S[SigLIP2 text encoder] --> R
    R --> M[MCP tools]
    M --> H[Agent or local console]
```

## From images to memory

[train_cli](v6/train_cli.py) discovers images, classifies the input medium, deduplicates
identical content and assigns identifiers derived from content hashes. Seven descriptors
capture subject, composition, color, material, semantics, space and entropy. The
[perception pipeline](v6/perceptual_3d.py) combines instance masks, panoptic labels,
monocular depth, surface normals and estimated intrinsic properties. These are estimates
from images. They are not calibrated measurements of a physical scene.

[Scene and entity consolidation](v6/ocean_v6.py) groups observations into prototypes.
The [spatial field](v6/spatial_field.py) stores multiple placement modes per relation.
The export step caps the number of stored spatial pairs. The training count and the
exported count are separate fields. [B1](docs/B1.md) gives a worked example.

The [query model](v6/bchain_v6.py) learns associations among scene, camera, entity
and spatial features. Its weights ship separately from two compressed memory files.
The manifest describes the training run. A bundle does not include image files,
the ingestion models or the original database.

## From a prompt to a scene

1. [The server](v6/visualocean_v6_mcp.py) selects a locally installed bundle, reads the
   user's controls and encodes the prompt on CPU.
2. [The scene engine](v6/blueprint_v6.py) retrieves entities, appearance estimates and
   camera priors. The default compact response is suitable for agent context.
3. With `compact=false`, [the planner](v6/planner_v6.py) also supplies the interface
   schema for [optional assembly](v6/assembler_v6.py). An agent may instead write its
   own scene from the compact response.
4. A host can request more entities or spatial queries while writing code. The
   [orchestrator](v6/streaming_orchestrator_v62.py) accepts completed layer output.
   A rendered screenshot can be passed to the reflection tool for another assessment.

For inference, use `vo_v6_list_characters` to check the active character and installed
counts. The companion HTTP server is local to the computer. MCP uses newline-delimited
JSON over standard input and output. Logs go to standard error.

## Compatibility

The V6 runtime shares parts of the earlier Python engine. The five files listed in
[v4_pipeline/env_probe.json](v4_pipeline/env_probe.json) have an exact byte-level
integrity check. They are checked out with LF endings. Legacy dataset builders,
V5 character evaluations and the original B1 reconstruction scripts require
additional development data. The supported public training entry point is
`python -m v6.train_cli`. See [the test guide](CONTRIBUTING.md) for a small
self-contained input generator.
