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


# for eps in eps_values:
#     for s in pressure_values:
#         print(f"epsilon={eps}, pressure={s}: {dfs[eps][s].shape}")

# %%
# %%
belief_dimensions = [int(a) for a in range(10)]
belief_columns = [str(int(a)) for a in belief_dimensions]
edgelist = list(combinations(belief_dimensions, 2))
edges_columns = [f"w{a}{b}" for a, b in edgelist]
focal = 0

# edges_by_eps = {
#     eps: dfs[eps].loc[
#         dfs[eps].t == 100,
#         ["id"] + edges_columns
#     ].set_index("id")
#     for eps in eps_values
# }

# beliefs.plot(color="grey", legend=False, lw=0.2)

# for i in [9, 98]:
#     beliefs[i].plot(legend=False, lw=1)
#     ag_b = df.query(f"id=={i} & t==100.")[belief_columns]
#     ag_e = edges.loc[i]
#     G = nx.complete_graph(10)
#     G.nodes()
#     nx.set_node_attributes(G, ag_b, name="value")
#     nx.set_edge_attributes(G, dict(zip(edgelist, ag_e.values)), name="weight")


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
# for eps in eps_values:
#     for s in pressure_values:
#         print(
#             f"epsilon={eps}, pressure={s}:",
#             dfs[eps][s]["t"].tolist()
#         )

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

# T0 = 0
# T = 200
# window = 0

# dff_by_eps = {}
# df_pivot_by_eps = {}

# for eps in eps_values:

#     dff = beliefs_by_eps[eps].reset_index().melt(
#         id_vars=["t"],
#     )

#     if window > 0:
#         dff["belief_smooth"] = dff.groupby("id")["value"].transform(
#             lambda x: x.rolling(window, min_periods=1).mean()
#         )
#     else:
#         dff["belief_smooth"] = dff["value"]

#     dff_by_eps[eps] = dff

#     df_pivot_by_eps[eps] = dff.pivot(
#         index="t",
#         columns="id",
#         values="belief_smooth"
#     )
# for adaptive, w0 in zip([True], [0.2]):
#     fig, axs = plt.subplot_mosaic(
#     [
#         ["t", "hist", ".", "a0_eps0", "a0_eps1", ".", "a200_eps0", "a200_eps1"],
#         ["t", "hist", ".", "b0_eps0", "b0_eps1", ".", "b200_eps0", "b200_eps1"],
#     ],
#     width_ratios=[0.45, 0.20, 0.04, 0.2, 0.2, 0.06, 0.2, 0.2],
#     figsize=(22 / 2.54, 9 / 2.54),
# )

#     dim = 0
#     final_values = df.loc[df.t == T, ["id"] + belief_columns]
#     dff = beliefs.reset_index().melt(
#         id_vars=["t"],
#     )
#     if window > 0:
#         dff["belief_smooth"] = dff.groupby("id")["value"].transform(
#             lambda x: x.rolling(window, min_periods=1).mean()
#         )
#     else:
#         dff["belief_smooth"] = dff["value"]
#     df_pivot = dff.pivot(index="t", columns="id", values="belief_smooth")

#     colors = ["#27ae60", "#9b59b6"]  # plt.get_cmap("Dark2")
#     final_focal_values_by_eps = {}

#     for eps in eps_values:
#         beliefs = beliefs_by_eps[eps]

#         dff_eps = beliefs.reset_index().melt(
#             id_vars=["t"],
#         )

#         if window > 0:
#             dff_eps["belief_smooth"] = dff_eps.groupby("id")["value"].transform(
#                 lambda x: x.rolling(window, min_periods=1).mean()
#             )
#         else:
#             dff_eps["belief_smooth"] = dff_eps["value"]

#         final_focal_values_by_eps[eps] = dff_eps.loc[
#             dff_eps.t == T, ["id", "belief_smooth"]
#         ]

#     ags = [0]
#     for n, ag_i in enumerate(ags):

#         for eps in eps_values:
#             df_pivot_by_eps[eps][ag_i].plot(
#                 ax=axs["t"],
#                 lw=2.5,
#                 ls="-" if eps == 0.0 else "--",
#                 color=colors[n],
#                 alpha=1,
#                 legend=False,
#                 clip_on=False,
#             )

#         for t in [T0, T]:
#             for eps in eps_values:

#                 df_eps = dfs[eps]

#                 ag_b_t = df_eps.query(
#                     f"id=={ag_i} & t=={t}"
#                 )[belief_columns]

#                 edges = df_eps.loc[
#                     df_eps.t == t,
#                     ["id"] + edges_columns
#                 ].set_index("id")

#                 ag_e_t = edges.loc[ag_i]

#                 ax_net = axs[f"{string.ascii_lowercase[n]}{t}_eps{int(eps)}"]

#                 plot_BN_ax(
#                     ag_b_t,
#                     ag_e_t,
#                     ax_net,
#                     intStart=100,
#                     intEnd=150,
#                     scaleN=80,
#                     scaleE=1.4,
#                     t=t,
#                     highlightfocal=True,
#                     layout="spring" if int(adaptive) and t > 0 else "circle",
#                     seed=1 + 3 * 32 if ag_i == 61 else 2 + 3 * 32
#     )
#     for l in ["a", "b"]:
#         for eps in eps_values:
#             eps_label = int(eps)

#             arrow = patches.ConnectionPatch(
#                 (1.1, 0.5),
#                 (0, 0.5),
#                 coordsA=axs[f"{l}{T0}_eps{eps_label}"].transAxes,
#                 coordsB=axs[f"{l}{T}_eps{eps_label}"].transAxes,
#                 color="black",
#                 arrowstyle="-|>",
#                 mutation_scale=10,
#                 linewidth=1,
#             )

#             axs[f"{l}{T0}_eps{eps_label}"].text(
#                 1.07,
#                 0.02,
#                 rf"$t={T0}$",
#                 ha="right",
#                 va="bottom",
#                 transform=axs[f"{l}{T0}_eps{eps_label}"].transAxes,
#                 fontsize=smallfs,
#                 rotation=40,
#             )

#             axs[f"{l}{T}_eps{eps_label}"].text(
#                 1.07,
#                 0.02,
#                 rf"$t={T}$",
#                 ha="right",
#                 va="bottom",
#                 transform=axs[f"{l}{T}_eps{eps_label}"].transAxes,
#                 fontsize=smallfs,
#                 rotation=40,
#             )

#             fig.patches.append(arrow)

#     fig.subplots_adjust(
#         wspace=0.05, hspace=0.05, top=0.91, bottom=0.02, left=0.07, right=0.99
#     )

#     for n, (i, y) in enumerate(zip(ags, [0.93, 0.43])):
#         bboxprops = dict(
#             boxstyle="round",
#             facecolor=colors[n],
#             edgecolor=colors[n],
#             alpha=1,
#         )
#         fig.text(
#             0.77,
#             y,
#             f"agent {i}",
#             fontdict={"fontsize": smallfs, "bbox": bboxprops, "color": "white"},
#         )
#     # fig.set_facecolor("pink")
#     for n, ax in enumerate([
#     axs["t"],
#     axs[f"a{T0}_eps0"],
#     axs[f"b{T0}_eps0"],
#     ]):
#         ax.text(
#             -0.12 if n == 0 else 0,
#             0.975,
#             string.ascii_uppercase[n],
#             fontsize=12,
#             fontdict={"weight": "bold"},
#             va="top",
#             ha="left",
#             transform=ax.transAxes,
#         )
#     axs["t"].set_xlabel("time $t$")
#     # print(ags, df.loc[df.t == 100].set_index("id").tb_tot[ags])
#     # print(ags, df.loc[df.t == 100].set_index("id").tb_foc[ags])
#     for nn, n in enumerate([-1, 1]):
#         axs["b0_eps0"].text(
#             -0.2,
#             0.0 + 0.11 * nn,
#             r"$\omega_{ij}>0$" if n == 1 else r"$\omega_{ij}<0$",
#             ha="left",
#             va="bottom",
#             rotation=0,
#             fontsize=smallfs,
#             transform=axs["b0_eps0"].transAxes,
#             color=cmapE(normE(n)),
#         )
#     ax_hist = axs["hist"]
#     ax_hist.sharey(axs["t"])

#     bins = np.linspace(-1.001, 1.001, 21)

#     for eps, color in zip(eps_values, colors):
#         sns.histplot(
#             data=final_focal_values_by_eps[eps],
#             y="belief_smooth",
#             bins=bins,
#             color=color,
#             element="step",
#             fill=False,
#             linewidth=1.5,
#             ax=ax_hist,
#             label=rf"$\epsilon={eps:.0f}$",
#         )

#     ax_hist.set_ylabel("")
#     ax_hist.set_xlabel("Number of agents")
#     ax_hist.set_ylim(-1, 1)
#     ax_hist.legend(fontsize=smallfs)
#     ax_hist.grid(False)
# axs["t"].set_title(
# "Example simulation: belief dynamics for two epsilon values",
# fontsize=smallfs,
# )
# fname = "2026-04_figs/fig2_epsilon_comparison"
# if not os.path.isdir(fname.split("/")[0]):
#     os.mkdir(fname.split("/")[0])
# plt.savefig(fname + ".png", dpi=600)

# for eps in eps_values:
#     print(
#         f"epsilon={eps}, t={T}:",
#         np.sign(
#             final_focal_values_by_eps[eps]["belief_smooth"]
#         ).value_counts().sort_index()
#     )
# for eps in eps_values:
#     before_values = dff_by_eps[eps].loc[
#         dff_by_eps[eps]["t"].between(91, 100)
#     ].groupby("id")["belief_smooth"].mean()

#     print(
#         f"epsilon={eps}, before-pressure average:",
#         np.sign(before_values).value_counts().sort_index()
#     )
# print(f"t={95.5}", np.sign(final_focal_values).value_counts().sort_index())
# print("t=100: Hpers", df.loc[df.t == 100].set_index("id").loc[ags]["Hpers"])

# %% 50-seed epsilon comparison
