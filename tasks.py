"""Complete the four original visualization tasks. Keep plotting separate from fitting."""
import matplotlib.colors as mcolors
from matplotlib.lines import Line2D
import numpy as np
from matplotlib.ticker import MultipleLocator, FormatStrFormatter
import matplotlib.pyplot as plt
# Task #1, slides 43–46 — 2D decision regions
def plot_regions(ax, xx, yy, region, X, y):
    # TODO A: contourf for predicted labels, scatter for measured labels, axis units.
    #raise NotImplementedError("TODO A: 2D decision regions")
    #背景颜色
    fresh_colors = ["#8BBADC", "#E5C49F", "#B3EAC9"]
    custom_cmap = mcolors.ListedColormap(fresh_colors)
    ax.contourf(xx, yy, region, levels=[-0.5, 0.5, 1.5, 2.5], alpha=0.6, cmap=custom_cmap)
    #散点
    point_colors = ["#15629E", "#B26B29", "#28A058"]  
    for i in range(3):
        ax.scatter(X[y == i, 0], X[y == i, 1], color=point_colors[i], edgecolors='k', s=25, linewidth=0.8)
    #坐标轴
    ax.set_xlabel("x3 petal length (cm)")
    ax.set_ylabel("x4 petal width (cm)")
    #图例
    class_names = ['setosa', 'versicolor', 'virginica']
    handles = [Line2D([0], [0], marker='o', color='w',
                      markerfacecolor=point_colors[i], markeredgecolor='k',
                      markersize=8, label=class_names[i]) for i in range(3)]
    ax.legend(handles=handles, loc='best', fontsize=10)

# Task #1, slides 47–49 — probability maps for each classifier
def plot_probabilities(axes, xx, yy, probabilities, class_names):
    # TODO B: one panel per class, same 0..1 levels and meaningful colorbars.
    #raise NotImplementedError("TODO B: class probability maps")
    levels = np.linspace(0, 1, 11)
    #三个子图
    for i, (ax, name) in enumerate(zip(axes, class_names)):
        p_class = probabilities[..., i]
        im = ax.contourf(xx, yy, p_class, levels=levels, vmin=0, vmax=1)
        fig = ax.get_figure()
        fig.colorbar(im, ax=ax, ticks=[0, 0.5, 1.0])        
        #坐标轴
        ax.set_xlabel("x3 petal length (cm)")
        ax.set_ylabel("x4 petal width (cm)")
        #子图标题
        ax.set_title(name.capitalize())

# Task #2, slides 50–52 — binary decision plane
def plot_boundary_3d(ax, model, X, y):
    # TODO C: observed points + linear binary 0.5 boundary plane.
    # The supplied binary model is fitted in raw feature units.
    #raise NotImplementedError("TODO C: 3D decision boundary")
    #绘制散点
    point_colors = {1: "#B26B29", 2: "#28A058"}
    class_names = {1: "versicolor", 2: "virginica"}
    for cls in [1, 2]:
        m = y == cls
        ax.scatter(X[m, 1], X[m, 0], X[m, 2],
                   color=point_colors[cls], edgecolors='k',
                   s=30, linewidth=0.6, depthshade=False,
                   label=class_names[cls])
    #决策平面
    #逻辑回归决策边界：w2*x2 + w3*x3 + w4*x4 + b = 0
    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2 = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 25)
    x3 = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 25)
    x3_grid, x2_grid = np.meshgrid(x3, x2)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    #限制z轴和平面显示范围
    z_min=X[:, 2].min() - 0.2
    z_max=X[:, 2].max() + 0.2
    x4_grid = np.where((x4_grid >= z_min) & (x4_grid <= z_max), x4_grid, np.nan)
    ax.plot_surface(x3_grid, x2_grid, x4_grid,
                    alpha=0.35, color="#8BBADC",
                    edgecolor="none", shade=True)
    ax.set_zlim(z_min, z_max)
    #x轴
    ax.set_xlim(3, 7)
    ax.xaxis.set_major_locator(MultipleLocator(0.5))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%.1f'))
    #y轴
    ax.set_ylim(2,3.75)
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    #坐标轴
    ax.set_xlabel("x3 petal length (cm)")
    ax.set_ylabel("x2 sepal width (cm)")
    ax.set_zlabel("x4 petal width (cm)")
    ax.xaxis.set_inverted(True)
    #图例
    ax.legend(loc="upper left", fontsize=9)

# Task #3, slide 53 — probabilities in 3D
def plot_probability_3d(ax, model, X, y):
    # TODO D: sample a 3D grid and show a class probability with a fixed scale.
    # Supplement the volume with slices if helpful. Label all three features.
    #raise NotImplementedError("TODO D: 3D probability view")
    #生成3D网格 (11x15x11)
    x2_vals = np.linspace(2.0, 3.75, 11)
    x3_vals = np.linspace(3.0, 7.0, 15)
    x4_vals = np.linspace(1.0, 2.6, 11)
    g2, g3, g4 = np.meshgrid(x2_vals, x3_vals, x4_vals, indexing='ij')
    #预测概率
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    p = model.predict_proba(probes)
    p_virg = p[:, 1].reshape(g2.shape)
    #美化
    cmap = plt.cm.viridis
    new_cmap = mcolors.LinearSegmentedColormap.from_list(
        'viridis_light', cmap(np.linspace(0.15, 1.0, 256)))
    norm = mcolors.Normalize(vmin=0, vmax=1)
    #绘制密集探针小方块
    #depthshade=False关闭深度变暗
    ax.scatter(g3.ravel(), g2.ravel(), g4.ravel(),
               c=p_virg.ravel(), cmap=new_cmap, norm=norm,
               s=8, marker='s', alpha=0.55, edgecolors='none', 
               depthshade=False)
    #散点
    colors_obs = {1: "#D2691E", 2: "#2ECC71"}
    for cls in [1, 2]:
        m = y == cls
        ax.scatter(X[m, 1], X[m, 0], X[m, 2],
                   color=colors_obs[cls], edgecolors='k',
                   s=25, linewidth=0.8, depthshade=False,
                   label=f'{"versicolor" if cls==1 else "virginica"} (observed)')
    #坐标轴与标题
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.set_xlabel("x3 petal length (cm)")
    ax.set_ylabel("x2 sepal width (cm)")
    ax.set_zlabel("x4 petal width (cm)")
    ax.set_xlim(3.0, 7.0); ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_inverted(True)
    ax.set_ylim(2.0, 3.75); ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_zlim(1.0, 2.6); ax.zaxis.set_major_locator(MultipleLocator(0.2))
    #颜色条
    sm = plt.cm.ScalarMappable(cmap=new_cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8, pad=0.1)
    cbar.set_label("P(virginica) at probe")
    cbar.set_ticks([0.0, 0.5, 1.0])
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

# Task #4, slides 54–57 — optional hook for a saved-state extension
def draw_frame(ax, state, grid, shape, X, y):
    # Optional Task 4 extension: use a saved (W,b) pair, without retraining.
    raise NotImplementedError("Optional TODO: learning animation")

#Task #4:3D决策面+概率面叠加图
def plot_combined_3d(ax, model, X, y):
    #生成3D网格 (11x15x11)
    x2_vals = np.linspace(2.0, 3.75, 11)
    x3_vals = np.linspace(3.0, 7.0, 15)
    x4_vals = np.linspace(1.0, 2.6, 11)
    g2, g3, g4 = np.meshgrid(x2_vals, x3_vals, x4_vals, indexing='ij')
    #预测概率
    probes = np.column_stack([g2.ravel(), g3.ravel(), g4.ravel()])
    p = model.predict_proba(probes)
    p_virg = p[:, 1].reshape(g2.shape)
    #美化
    cmap = plt.cm.viridis
    new_cmap = mcolors.LinearSegmentedColormap.from_list(
        'viridis_light', cmap(np.linspace(0.15, 1.0, 256)))
    norm = mcolors.Normalize(vmin=0, vmax=1)
    #绘制密集探针小方块
    #depthshade=False关闭深度变暗
    ax.scatter(g3.ravel(), g2.ravel(), g4.ravel(),
               c=p_virg.ravel(), cmap=new_cmap, norm=norm,
               s=8, marker='s', alpha=0.55, edgecolors='none', 
               depthshade=False)
    #散点
    colors_obs = {1: "#D2691E", 2: "#2ECC71"}
    for cls in [1, 2]:
        m = y == cls
        ax.scatter(X[m, 1], X[m, 0], X[m, 2],
                   color=colors_obs[cls], edgecolors='k',
                   s=25, linewidth=0.8, depthshade=False,
                   label=f'{"versicolor" if cls==1 else "virginica"} (observed)')
    #坐标轴与标题
    ax.set_title("P(virginica) on a 3D probe grid")
    ax.set_xlabel("x3 petal length (cm)")
    ax.set_ylabel("x2 sepal width (cm)")
    ax.set_zlabel("x4 petal width (cm)")
    ax.set_xlim(3.0, 7.0); ax.xaxis.set_major_locator(MultipleLocator(0.5)); ax.xaxis.set_inverted(True)
    ax.set_ylim(2.0, 3.75); ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.set_zlim(1.0, 2.6); ax.zaxis.set_major_locator(MultipleLocator(0.2))
    #颜色条
    sm = plt.cm.ScalarMappable(cmap=new_cmap, norm=norm)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax, shrink=0.8, pad=0.1)
    cbar.set_label("P(virginica) at probe")
    cbar.set_ticks([0.0, 0.5, 1.0])
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.3)

    w2, w3, w4 = model.coef_[0]
    b = model.intercept_[0]
    x2 = np.linspace(X[:, 0].min() - 0.2, X[:, 0].max() + 0.2, 25)
    x3 = np.linspace(X[:, 1].min() - 0.2, X[:, 1].max() + 0.2, 25)
    x3_grid, x2_grid = np.meshgrid(x3, x2)
    x4_grid = -(w2 * x2_grid + w3 * x3_grid + b) / w4
    #限制z轴和平面显示范围
    z_min=X[:, 2].min() - 0.2
    z_max=X[:, 2].max() + 0.2
    x4_grid = np.where((x4_grid >= z_min) & (x4_grid <= z_max), x4_grid, np.nan)
    ax.plot_surface(x3_grid, x2_grid, x4_grid,
                    alpha=0.35, color="#8BBADC",
                    edgecolor="none", shade=True)
    ax.set_zlim(z_min, z_max)

#调用入口
if __name__ == '__main__':
    from sklearn.datasets import load_iris
    from sklearn.linear_model import LogisticRegression
    
    #加载数据
    iris = load_iris()
    X_raw = iris.data
    y_raw = iris.target
    
    #只保留 versicolor(1) 和 virginica(2)
    mask = (y_raw == 1) | (y_raw == 2)
    X = X_raw[mask][:, [1, 2, 3]]  # [sepal width, petal length, petal width]
    y = y_raw[mask]
    
    #训练模型
    model = LogisticRegression()
    model.fit(X, y)
    
    #绘图
    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection='3d')
    plot_combined_3d(ax, model, X, y)
    plt.tight_layout()
    plt.savefig('task2_task3_combined.png', dpi=150)
    print("已保存 task2_task3_combined.png")
    plt.show()