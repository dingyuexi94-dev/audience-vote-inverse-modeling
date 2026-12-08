"""Reproducible mathematical illustrations; no competition records are used."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from .inference import max_entropy
from .sampling import hit_and_run
from .sensitivity import weighted_scores, critical_weights

NAVY="#142B40"; BLUE="#537C9D"; PALE="#E8EDF3"; PAPER="#F7F6F2"; GOLD="#B88A44"
SCORES=np.array([0.60,0.50,0.40]); ELIMINATED=0


def style():
    plt.rcParams.update({"figure.facecolor":PAPER,"axes.facecolor":PAPER,"axes.edgecolor":NAVY,"text.color":NAVY,"axes.labelcolor":NAVY,"xtick.color":NAVY,"ytick.color":NAVY,"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,"savefig.facecolor":PAPER,"figure.dpi":120})


def example():
    result=max_entropy(SCORES, ELIMINATED)
    if result.status != "optimal" or result.shares is None: raise RuntimeError("Example solver failed: " + result.status)
    samples=hit_and_run(SCORES, ELIMINATED, [0.2, 0.35, 0.45], draws=3500,burn=1000,thin=2,seed=4710)
    return result.shares,samples


def constraints():
    A=[]; b=[]
    for i in range(1,3):
        row=np.zeros(3); row[0]=1; row[i]=-1
        A.append(row);b.append(SCORES[i]-SCORES[0])
    return np.array(A),np.array(b)


def feasible_vertices():
    # Pair intersections of boundary planes v_i=0 and elimination inequalities.
    A,b=constraints(); planes=[(np.eye(3)[i],0.) for i in range(3)] + list(zip(A,b))
    points=[]
    from itertools import combinations
    for (a1,b1),(a2,b2) in combinations(planes,2):
        matrix=np.vstack([np.ones(3),a1,a2])
        if abs(np.linalg.det(matrix))<1e-10:continue
        x=np.linalg.solve(matrix,np.array([1.,b1,b2]))
        if np.all(x>=-1e-9) and np.all(A@x<=b+1e-9):points.append(x)
    points=np.unique(np.round(points,10),axis=0)
    if len(points)<3:raise ValueError("Example feasible set is degenerate")
    xy=project(points); return xy[ConvexHull(xy).vertices]


def project(v):
    v=np.asarray(v);return np.column_stack([v[:,1]+0.5*v[:,2],np.sqrt(3)/2*v[:,2]])


def plot_feasible(estimate,samples):
    fig,ax=plt.subplots(figsize=(8,6)); triangle=np.array([[0,0],[1,0],[.5,np.sqrt(3)/2]])
    ax.add_patch(Polygon(triangle,facecolor='white',edgecolor=BLUE,lw=1.5))
    ax.add_patch(Polygon(feasible_vertices(),facecolor=PALE,edgecolor=BLUE,lw=1.5))
    xy=project(samples[::5]);ax.scatter(xy[:,0],xy[:,1],s=6,color=BLUE,alpha=.20,label="Hit-and-run draws")
    pt=project(estimate[None,:])[0];ax.scatter(*pt,s=140,color=GOLD,marker='*',edgecolor=NAVY,zorder=4,label="Maximum entropy")
    for (x,y),label in zip(triangle,['A = 1','B = 1','C = 1']):ax.text(x,y-.045 if y==0 else y+.025,label,ha='center',fontsize=10)
    ax.set_title("Feasible vote space",loc='left',fontweight='bold',fontsize=17,pad=16);ax.text(0,1.01,"MATHEMATICAL EXAMPLE  /  THREE CANDIDATES",transform=ax.transAxes,color=BLUE,fontsize=9)
    ax.legend(loc='upper right',frameon=False);ax.set_aspect('equal');ax.axis('off');fig.tight_layout();return fig


def plot_uncertainty(estimate,samples):
    A,b=constraints(); ranges=[]
    for i in range(3):
        c=np.eye(3)[i]; lo=linprog(c,A_ub=A,b_ub=b,A_eq=[np.ones(3)],b_eq=[1],bounds=(0,None),method='highs'); hi=linprog(-c,A_ub=A,b_ub=b,A_eq=[np.ones(3)],b_eq=[1],bounds=(0,None),method='highs')
        if not lo.success or not hi.success:raise RuntimeError("Range calculation failed")
        ranges.append((lo.fun,-hi.fun))
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),gridspec_kw={'width_ratios':[1,1.25]}); fig.suptitle("Vote-share uncertainty",x=.08,ha='left',fontsize=17,fontweight='bold');
    for i,(lo,hi) in enumerate(ranges):
        axes[0].plot([lo,hi],[i,i],lw=7,color=PALE,solid_capstyle='round');axes[0].scatter(estimate[i],i,color=GOLD,s=65,zorder=4)
        q=np.quantile(samples[:,i],[.025,.975]);axes[0].plot(q,[i,i],color=BLUE,lw=2)
        axes[1].hist(samples[:,i],bins=35,density=True,histtype='step',lw=2,label='ABC'[i],color=[NAVY,BLUE,GOLD][i])
    axes[0].set_yticks(range(3),['A','B','C']);axes[0].invert_yaxis();axes[0].set(xlabel='Vote share',title='Feasible range / sample interval');axes[1].set(xlabel='Vote share',ylabel='Sample density',title='Conditional sample distribution');axes[1].legend(frameon=False)
    fig.text(.08,.02,'MATHEMATICAL EXAMPLE  -  Pale: exact marginal range  |  Blue: 2.5-97.5% sample quantiles  |  Gold: maximum entropy',fontsize=8,color=BLUE);fig.tight_layout(rect=(0,.055,1,.91));return fig


def plot_sensitivity(estimate):
    weights=np.linspace(0,1,501); curves=np.array([weighted_scores(SCORES,estimate,w) for w in weights]);fig,ax=plt.subplots(figsize=(9,5))
    for i,color in enumerate([NAVY,BLUE,GOLD]):ax.plot(weights,curves[:,i],color=color,lw=2.5,label='Candidate '+ 'ABC'[i])
    crossings=critical_weights(SCORES,estimate)
    for _,_,w in crossings: ax.axvline(w,color='#a8b9c7',ls='--',lw=1)
    boundaries=sorted(set([0.0,1.0]+[w for _,_,w in crossings]))
    for left,right in zip(boundaries[:-1],boundaries[1:]):
        mid=(left+right)/2
        if right-left > .04:
            loser=int(np.argmin(weighted_scores(SCORES,estimate,mid)))
            ax.text(mid,.02,'lowest: '+'ABC'[loser],ha='center',va='bottom',fontsize=8,color=BLUE,transform=ax.get_xaxis_transform())
    ax.set(xlabel='Weight on fan share',ylabel='Combined score');ax.set_xlim(0,1);ax.legend(frameon=False);ax.grid(alpha=.18);ax.set_title('Voting rule sensitivity',loc='left',fontsize=17,fontweight='bold',pad=15)
    fig.text(.12,.02,'MATHEMATICAL EXAMPLE  -  Dashed lines: pairwise equalities (not all imply a change of lowest score)',fontsize=8,color=BLUE);fig.tight_layout(rect=(0,.05,1,1));return fig


def render_all(output_dir="figures"):
    style();output=Path(output_dir);output.mkdir(parents=True,exist_ok=True); estimate,samples=example()
    for name,fig in [('feasible-vote-space.png',plot_feasible(estimate,samples)),('vote-share-uncertainty.png',plot_uncertainty(estimate,samples)),('voting-rule-sensitivity.png',plot_sensitivity(estimate))]:
        fig.savefig(output/name,dpi=180,bbox_inches='tight');plt.close(fig)

if __name__ == '__main__': render_all()
