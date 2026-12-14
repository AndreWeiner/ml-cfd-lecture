"""ml-cfd/bin/python notebooks/cylinder_setup_figure.py notebooks/media

Near-cylinder geometry from test_cases/cylinder2D/system/blockMeshDict.
Velocity and rotation conventions follow cylinder_trial.configure.
"""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from figure_style import WIDTH_MM, figure_style, resolve_renderer
from figure_utils import save_theme_variants


def draw():
    plt.rcParams.update(figure_style(use_tex=True))
    plt.rcParams['axes.prop_cycle'] = plt.rcParamsDefault['axes.prop_cycle']
    neutral = plt.rcParams['text.color']
    width = WIDTH_MM['double']/25.4
    fig = plt.figure(figsize=(width, 4))
    # Align each cylinder axis with the corresponding extremum in the trace.
    left, span = .113, .85
    for phase, sign, color in [(.25, 1, 'C1'), (.75, -1, 'C4')]:
        center = left+span*phase
        ax = fig.add_axes([center-.19,.43,.38,.54])
        ax.set(xlim=(-2.2,2.2), ylim=(-2.1,2.2), aspect='equal')
        ax.axis('off')
        # Coordinates in diameters, with the cylinder axis at (0,0).
        for y in (-2,2.1):
            ax.plot([-2,2.05],[y,y],color=neutral)
        def profile(y):
            h = (y+2)/4.1
            return -2 + .98*4*h*(1-h)
        y = np.linspace(-2,2.1,121)
        ax.plot(profile(y),y,color='C0',lw=1.1)
        for h in y[10:-1:10]:
            ax.annotate('',(profile(h),h),(-2,h),
                        arrowprops=dict(arrowstyle='-|>',color='C0',shrinkA=0,shrinkB=0,lw=1.1))
        ax.text(-1.28,1.52,r'$u_{\rm in}(y)$',ha='left',va='center')
        ax.add_patch(Circle((0,0),.5,fc='C7',alpha=.3))
        ax.add_patch(Circle((0,0),.5,fill=False,ec=neutral,lw=1.4))
        ax.plot(0,0,'o',color=neutral,ms=4)
        angles=np.deg2rad(np.linspace(-42,215,140)*sign)
        x,y=.75*np.cos(angles),.75*np.sin(angles)
        ax.plot(x[:-5],y[:-5],color=color,lw=2.3)
        ax.annotate('',(x[-1],y[-1]),(x[-7],y[-7]),
                    arrowprops=dict(arrowstyle='-|>',color=color,lw=2.3,
                                    mutation_scale=14,shrinkA=0,shrinkB=0))
        ax.text(.24,1.48,r'$+\omega_{\max}$' if sign>0 else r'$-\omega_{\max}$',
                color=color,ha='center',va='center',fontsize=13)
        for h in (-.5,.5):
            ax.plot([.83,1.48],[h,h],lw=.8,color=neutral)
        ax.annotate('',(1.25,.5),(1.25,-.5),
                    arrowprops=dict(arrowstyle='<->',color=neutral,shrinkA=0,shrinkB=0,lw=1))
        ax.text(1.43,0,r'$D$',va='center')
    ax=fig.add_axes([left,.105,span,.28])
    ax.set(xlim=(0,1),ylim=(-1.24,1.24),xticks=[0,.25,.5,.75,1],
           xticklabels=['0',r'$T/4$',r'$T/2$',r'$3T/4$',r'$T$'],
           yticks=[-1,0,1],yticklabels=[r'$-\omega_{\max}$','0',r'$+\omega_{\max}$'])
    ax.spines[['top','right']].set_visible(False)
    ax.axhline(0,color=neutral,lw=.8)
    ax.text(1.025,0,r'$t$',va='center',transform=ax.get_yaxis_transform())
    ax.text(-.025,1.16,r'$\omega(t)$',transform=ax.transAxes,ha='center')
    for start,color in [(0,'C1'),(.5,'C4')]:
        t=np.linspace(start,start+.5,151)
        ax.plot(t,np.sin(2*np.pi*t),lw=2.2,color=color)
        phase=start+.25
        height=np.sin(2*np.pi*phase)
        ax.plot([phase,phase],[-1.24,height],ls=':',lw=1,color=neutral,alpha=.7)
        ax.plot(phase,height,'o',color=color,ms=6)
    return fig


if __name__ == '__main__':
    resolve_renderer('latex')
    save_theme_variants(draw,Path(sys.argv[1])/'bo-rotation.svg')
