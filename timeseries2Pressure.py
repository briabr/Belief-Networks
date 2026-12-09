# %%
import matplotlib as mpl
import numpy as np
import pandas as pd
from itertools import combinations
import string
import networkx as nx
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import patches
import string
import os

sns.set_style("ticks", {"axes.linewidth": 0.5})
smallfs = 8
bigfs = 9
plt.rc("font", family="sans-serif")
plt.rc("font", size=smallfs)  # Ticklabels, legend labels, etc.
plt.rc("axes", labelsize=bigfs)  # Axis labels
plt.rc("axes", titlesize=bigfs)  # Titles
plt.rcParams.update({"font.size": bigfs})
plt.rcParams.update({"axes.titlesize": bigfs})
plt.rcParams.update({"axes.labelsize": bigfs})
plt.rcParams.update({"legend.fontsize": smallfs})

cmapE = mpl.colors.LinearSegmentedColormap.from_list(
    "edge_diverge",
    [
        (0.00, "#2ec4b6"),  # -1 : teal
        (0.50, "#d0d0d0"),  #  0 : light grey
        (1.00, "#f4a139"),  # +1 : amber-orange
    ],
)
normE = plt.Normalize(vmin=-1, vmax=1)
cmap = plt.get_cmap("coolwarm")
norm = plt.Normalize(vmin=-1, vmax=1)

# %%
init_w = 0.2
fixedBNat100 = False
seed = list(range(50))
pressure_values = [0, 1, 2, 4, 8, 16]
eps_values = [0.0, 1.0]

dfs = {}
for eps in eps_values:
    dfs[eps] = {}

    for s in pressure_values:
        dfs[eps][s] = {}

        for seed in range(50):
            dfs[eps][s][seed] = pd.read_csv(
                f"simOut_n1/sim_init_w{init_w:.2f}_beta3.00_eps{eps:.2f}_ext_strength{s}_seed{seed}.csv"
            )
        print(
            f"epsilon={eps}, pressure={s}:",
            dfs[eps][s][0].shape
        )
df = dfs[0.0][4]
print(dfs[eps][s][0].columns.tolist())
beliefs_by_eps_pressure = {}

for eps in eps_values:
    beliefs_by_eps_pressure[eps] = {}

    for s in pressure_values:

        all_seeds = pd.concat(
            [dfs[eps][s][seed][["t", "0"]] for seed in range(50)],
            ignore_index=True
        )

        beliefs_by_eps_pressure[eps][s] = (
            all_seeds.groupby("t")["0"].mean()
        )
for eps in eps_values:
    for s in pressure_values:
        print(f"\nEpsilon={eps}, Pressure={s}")
        print(beliefs_by_eps_pressure[eps][s].round(4).to_string())

# %%
belief_dimensions = [int(a) for a in range(10)]
belief_columns = [str(int(a)) for a in belief_dimensions]
edgelist = list(combinations(belief_dimensions, 2))
edges_columns = [f"w{a}{b}" for a, b in edgelist]
focal = 0

# %%
def plot_BN_ax(
    ag_b,
    ag_e,
    ax,
    t,
    intStart=100,
    intEnd=150,
    scaleE=1,
    scaleN=100,
    highlightfocal=True,
    layout="spring",
    seed=1,
):
    G = nx.complete_graph(10)
    nx.set_node_attributes(G, ag_b, name="value")
    nx.set_edge_attributes(G, dict(zip(edgelist, ag_e.values)), name="weight")
    widths = [
    scaleE * abs(G.edges[e]["weight"])
    for e in edgelist]
    edge_colors = [cmapE(normE(G.edges[e]["weight"])) for e in edgelist]
    amin, amax = (0.5, 0.95)
    alphas = [
        np.clip(amin + (amax - amin) * np.abs(G.edges[e]["weight"]) / 5, 0, 1)
        for e in edgelist
    ]
    if layout == "circle":
        pos = nx.circular_layout(G)
    else:
        pos = nx.spring_layout(G, weight="weight", seed=seed, k=1.25)
    nx.draw_networkx_edges(
        G=G,
        pos=pos,
        edge_color=edge_colors,
        width=widths,
        alpha=alphas,
        edgelist=edgelist,
        ax=ax,
    )
    node_colors = [cmap(norm(ag_b[dim])) for dim in belief_columns]
    nx.draw_networkx_nodes(
        G=G,
        pos=pos,
        nodelist=belief_dimensions,
        node_color=node_colors,
        node_size=scaleN,
        ax=ax,
    )
    nodelistMod = [int(dim) for dim in belief_columns if abs(ag_b[dim]).values < 0.7]
    nodelistEx = [int(dim) for dim in belief_columns if abs(ag_b[dim]).values >= 0.7]
    nodelabelsMod = [dim if not dim == focal else r"foc" for dim in nodelistMod]
    nodelabelsEx = [dim if not dim == focal else r"foc" for dim in nodelistEx]
    nx.draw_networkx_labels(
        G=G,
        pos=pos,
        labels=dict(zip(nodelistEx, nodelabelsEx)),
        font_size=7,
        font_color="whitesmoke",
        ax=ax,
    )
    nx.draw_networkx_labels(
        G=G,
        pos=pos,
        labels=dict(zip(nodelistMod, nodelabelsMod)),
        font_size=7,
        font_color="k",
        ax=ax,
    )
    if highlightfocal:
        ax.plot(
            pos[focal][0],
            pos[focal][1],
            marker="o",
            ms=12,
            markerfacecolor="None",
            markeredgecolor="gold",
            markeredgewidth=4,
            zorder=-1,
        )
    if intStart is not None:
        if t > intStart and t <= intEnd:
            ax.text(
                0.5,
                1,
                f"pressure",
                va="top",
                ha="center",
                transform=ax.transAxes,
                color="orange",
            )
    ax.axis(False)
    ax.set_facecolor((0, 0, 0, 0))
    y0, yh = ax.get_ylim()
    ax.set_ylim(y0 * 1.1, yh * 1.1)
    x0, xh = ax.get_xlim()
    ax.set_xlim(x0 * 1.1, xh * 1.1)
    return ax
# %%

for eps in eps_values:
    for s in pressure_values:
        print(
            f"epsilon={eps}, pressure={s}:",
            beliefs_by_eps_pressure[eps][s].shape
        )

# %% Plot focal belief over time: compare pressure strengths

fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

for ax, eps in zip(axes, eps_values):

    for s in pressure_values:

        # Extract the focal agent's belief in dimension 0
        trajectory = beliefs_by_eps_pressure[eps][s]

        # Plot belief against simulation time
        ax.plot(
            trajectory.index,
            trajectory.values,
            marker="o",
            linewidth=2,
            label=f"Pressure = {s}"
        )

    # Mark the beginning of external pressure
    ax.axvline(
        x=100,
        color="black",
        linestyle="--",
        alpha=0.6
    )

    ax.set_title(f"Epsilon = {eps}")
    ax.set_xlabel("Simulation time")
    ax.grid(True, alpha=0.3)
    ax.legend(title="External pressure")

axes[0].set_ylabel("Focal belief (dimension 0)")

fig.suptitle("Focal belief dynamics under different pressure strengths")

plt.tight_layout()
plt.show()
