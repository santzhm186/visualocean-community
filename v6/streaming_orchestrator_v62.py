"""VisualOcean V6.2 — Model-Agnostic Streaming Injection Orchestrator.

Wires BOTH requested streaming injection mechanisms cleanly for ANY closed-source or open-source LLM:
  1. **MCP Mid-Thought On-Demand Pull** (`vo_v6_recall_entity`, `vo_v6_spatial_prior`):
     Exposed as standard OpenAI-compatible function-calling tools during module generation so any
     tool-capable model (Claude / GPT / Gemini / DeepSeek / Qwen) can pull fresh entity PBR or
     Bench-and-Tree spatial memories mid-thought without exposing `<think>`.
  2. **Inter-Layer Incremental Retrieval Injection** (`vo_v6_layer_step_recall`):
     Automatically inspects the visible output of each completed orthogonal layer (zero `<think>` needed)
     and streams fresh non-duplicate character memories into the next layer's context.
  3. **Two-Round Soft-Buffer User Choice** (NO hard binding, NO coercive `MUST`):
     - Round 1 = Candidate A (freer model craft + gentle character memory buffer)
     - Round 2 (only if `gap >= 0.52`) = Candidate B (stronger non-`MUST` experiential alignment)
     - Both Candidate A and Candidate B are preserved cleanly so the **user decides**.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from v5.multiscale_planner import clean_js_factory
from v6.assembler_v6 import validate_v6_module
from v6.visualocean_v6_mcp import VisualOceanV62Service

# OpenAI-compatible tool definitions for mid-thought on-demand pulls
MID_THOUGHT_OPENAI_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "vo_v6_recall_entity",
            "description": (
                "Pull lived visual memory (palette, luminance, PBR roughness/metallic/emissive, 3D scale, "
                "and co-occurring neighbors) for any object, material, or motif from this character's VisualOcean."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "phrase": {"type": "string", "description": "Concrete object, surface, or motif to recall"},
                    "top_k": {"type": "integer", "default": 3},
                },
                "required": ["phrase"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "vo_v6_spatial_prior",
            "description": (
                "Query this character's learned multimodal 3D spatial prior (Bench-and-Tree Law) for natural "
                "relative placement peaks and anti-clipping valleys between a subject and a target object."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "subject_phrase": {"type": "string"},
                    "target_phrase": {"type": "string"},
                    "rel_kind": {"type": "string", "enum": ["subject_relative", "parent_attachment"], "default": "subject_relative"},
                },
                "required": ["subject_phrase", "target_phrase"],
            },
        },
    },
]


class V62StreamingOrchestrator:
    """Connects `VisualOceanV62Service` to any chat/tool-calling LLM client cleanly."""

    def __init__(self, service: VisualOceanV62Service) -> None:
        self.svc = service

    def execute_mid_thought_tool(self, character: str, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute one mid-thought pull tool call against the sealed V6.2 memory ocean."""
        if tool_name == "vo_v6_recall_entity":
            return self.svc.recall_entity(
                character=character,
                phrase=str(arguments.get("phrase", "")),
                top_k=int(arguments.get("top_k", 3)),
            )
        if tool_name == "vo_v6_spatial_prior":
            return self.svc.spatial_prior(
                character=character,
                subject_phrase=str(arguments.get("subject_phrase", "")),
                target_phrase=str(arguments.get("target_phrase", "")),
                rel_kind=str(arguments.get("rel_kind", "subject_relative")),
            )
        return {"error": f"unsupported_mid_thought_tool:{tool_name}"}

    def run_layer_with_mid_thought_tools(
        self,
        *,
        character: str,
        messages: list[dict[str, Any]],
        llm_call_fn: Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], dict[str, Any]],
        max_tool_hops: int = 4,
    ) -> dict[str, Any]:
        """Run one layer turn allowing up to `max_tool_hops` mid-thought VisualOcean pull calls.

        `llm_call_fn(messages, tools)` returns a dict with:
          - `content`: str
          - `thinking`: str (optional)
          - `tool_calls`: list[{id, name, arguments}] (optional)
        Works identically whether the LLM supports tool calling (closed/open tool APIs) or not!
        """
        convo = [dict(m) for m in messages]
        tool_trace: list[dict[str, Any]] = []

        for hop in range(max_tool_hops + 1):
            tools_arg = MID_THOUGHT_OPENAI_TOOLS if hop < max_tool_hops else None
            resp = llm_call_fn(convo, tools_arg)
            tcalls = resp.get("tool_calls") or []
            if not tcalls:
                return {
                    "content": resp.get("content", ""),
                    "thinking": resp.get("thinking", ""),
                    "tool_trace": tool_trace,
                }

            # Append assistant tool call request & execute each mid-thought VisualOcean pull
            convo.append(
                {
                    "role": "assistant",
                    "content": resp.get("content") or "",
                    "tool_calls": [
                        {
                            "id": tc.get("id") or f"call_{hop}_{i}",
                            "type": "function",
                            "function": {
                                "name": tc["name"],
                                "arguments": json.dumps(tc.get("arguments") or {}, ensure_ascii=False),
                            },
                        }
                        for i, tc in enumerate(tcalls)
                    ],
                }
            )
            for i, tc in enumerate(tcalls):
                args_obj = tc.get("arguments") or {}
                if isinstance(args_obj, str):
                    try:
                        args_obj = json.loads(args_obj)
                    except Exception:
                        args_obj = {}
                result = self.execute_mid_thought_tool(character, tc["name"], args_obj)
                tool_trace.append({"hop": hop, "tool": tc["name"], "arguments": args_obj, "result": result})
                convo.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id") or f"call_{hop}_{i}",
                        "name": tc["name"],
                        "content": json.dumps(result, ensure_ascii=False),
                    }
                )

        return {"content": "", "thinking": "", "tool_trace": tool_trace}

    @staticmethod
    def format_layer_delta_prompt(delta_pkt: dict[str, Any]) -> str:
        """Format an Inter-Layer Incremental Recall packet as gentle, concise context for the next layer."""
        ents = delta_pkt.get("delta_entities") or []
        sugs = delta_pkt.get("spatial_suggestions") or []
        if not ents and not sugs:
            return ""
        lines = [
            f"=== Inter-Layer Incremental Memory (resonated from `{delta_pkt.get('completed_role')}` for `{delta_pkt.get('next_role')}`) ==="
        ]
        for e in ents:
            lines.append(
                f"  - Emerged cue `{e.get('emerged_cue')}` -> `{e.get('label')}` "
                f"(palette={e.get('chromatic_palette', [])[:3]}, rough={e.get('roughness')}, "
                f"metal={e.get('metallic')}, emissive={e.get('emissive')}, size3d={e.get('size_3d')})"
            )
        for s in sugs:
            p0 = (s.get("peaks") or [{}])[0]
            lines.append(
                f"  - Spatial memory `{s.get('from_label')}` -> `{s.get('to_label')}`: peak_rel_xyz={p0.get('rel_xyz')}"
            )
        return "\n".join(lines)

    def build_layer_system_prompt(self, modality: str, interface_schema: dict[str, Any], *, soft_guidance: str) -> str:
        """Model-agnostic system prompt with Single-Closure ABI, exact dynamic contract, and ZERO `MUST`."""
        return (
            f"You are creating one orthogonal `{modality}` module inside VisualOcean V6.2.\n"
            f"Output one JavaScript module function inside a single ```js ... ``` block using the Single-Closure ABI:\n"
            f"  `{interface_schema['abi_signature']}`\n"
            f"Shared dynamic interface contract for this task:\n"
            f"  - state_schema: {json.dumps(interface_schema['state_schema'], ensure_ascii=False)}\n"
            f"  - initial_state: {json.dumps(interface_schema['initial_state'], ensure_ascii=False)}\n"
            f"  - host_primitives: {json.dumps(interface_schema['host_primitives'], ensure_ascii=False)}\n"
            f"Whenever you would like fresh visual intuition for a specific object, material, or spatial relation, "
            f"you can call `vo_v6_recall_entity` or `vo_v6_spatial_prior` mid-thought.\n"
            f"{soft_guidance}"
        )

    def package_user_choice_bundle(
        self,
        *,
        out_dir: Path,
        candidate_a: dict[str, Any],
        candidate_b: dict[str, Any] | None = None,
    ) -> Path:
        """Save both Candidate A (Round 1 freer buffer) and Candidate B (Round 2 deeper resonance) for user choice."""
        out_dir.mkdir(parents=True, exist_ok=True)
        rec = {
            "decision_owner": "user",
            "hard_binding": False,
            "candidate_a_round1_buffer": candidate_a,
            "candidate_b_round2_resonance": candidate_b,
        }
        p = out_dir / "user_choice_candidates.json"
        p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        return p
