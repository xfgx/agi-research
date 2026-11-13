import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

fig, ax = plt.subplots(figsize=(14, 9))
ax.set_xlim(0, 14); ax.set_ylim(0, 9); ax.axis("off")
fig.patch.set_facecolor("#0d1117")
ax.set_facecolor("#0d1117")

def box(x, y, w, h, title, lines, fc, ec):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.08,rounding_size=0.15",
                       fc=fc, ec=ec, lw=2)
    ax.add_patch(p)
    ax.text(x+w/2, y+h-0.33, title, ha="center", va="top", color="white",
            fontsize=12, fontweight="bold")
    for i, ln in enumerate(lines):
        ax.text(x+0.25, y+h-0.75-i*0.36, ln, ha="left", va="top",
                color="#c9d1d9", fontsize=8.8)

def arrow(x1, y1, x2, y2, color="#58a6ff"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>",
                 mutation_scale=18, lw=2, color=color))

ax.text(7, 8.6, "AGI Research Harness — Reference Architecture",
        ha="center", color="white", fontsize=18, fontweight="bold")
ax.text(7, 8.15, "DeepSeek (via Adaption) as the base policy; agentic cognition built around it",
        ha="center", color="#8b949e", fontsize=10.5)

box(0.4, 6.2, 3.0, 1.5, "Perception / I/O",
    ["• Text, files, tools", "• Multimodal adapters", "• Env & API signals"], "#161b22", "#30363d")
box(5.5, 6.2, 3.0, 1.5, "Base Model",
    ["• deepseek-v4-flash-1", "• via Adaption API", "• optional fine-tune"], "#1f2a44", "#58a6ff")
box(10.6, 6.2, 3.0, 1.5, "Memory & World Model",
    ["• episodic + semantic", "• vector + graph store", "• self-updating beliefs"], "#161b22", "#30363d")
box(4.2, 3.6, 5.6, 1.9, "Cognitive Core (Agent Loop)",
    ["• Planner  -> decomposes goals into sub-tasks",
     "• Reasoner -> multi-step, tool-augmented thinking",
     "• Critic   -> self-eval, verification, reflection",
     "• Controller -> routes to tools / memory / model"], "#23213a", "#bc8cff")
box(0.4, 3.9, 3.0, 1.4, "Tools / Actuators",
    ["• code exec (sandbox)", "• retrieval / web", "• approval-gated acts"], "#161b22", "#30363d")
box(10.6, 3.9, 3.0, 1.4, "Learning Loop",
    ["• adaptation / RFT", "• skill library", "• eval-driven updates"], "#161b22", "#30363d")
box(2.0, 1.4, 10.0, 1.3, "Safety & Alignment Layer",
    ["• approval gates on sensitive actions   • policy / guardrails   • provenance & audit logging",
     "• value alignment & refusal   • sandboxed execution   • human-in-the-loop oversight"], "#2a1f1f", "#f85149")
box(5.5, 0.1, 3.0, 0.95, "Evaluation",
    ["• generality benchmarks", "• transfer / OOD tests"], "#161b22", "#30363d")

arrow(3.4, 6.95, 5.5, 6.95)
arrow(8.5, 6.95, 10.6, 6.95)
arrow(7.0, 6.2, 7.0, 5.5)
arrow(3.4, 4.6, 4.2, 4.6)
arrow(9.8, 4.6, 10.6, 4.6)
arrow(7.0, 3.6, 7.0, 2.7, "#f85149")

ax.text(7, -0.15, "Research scaffold — not a claim of achieved AGI. Alignment layer gates every externally-effective action.",
        ha="center", color="#8b949e", fontsize=8.5, style="italic")

plt.tight_layout()
plt.savefig("assets/agi-architecture.png", dpi=160,
            facecolor=fig.get_facecolor(), bbox_inches="tight")
print("saved")
