"""Replot descriptive detection rates using only the adjacent released CSV."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

def render(folder):
    with (folder/"recall_bins.csv").open(encoding="utf-8-sig",newline="") as f:
        rows=list(csv.DictReader(f))
    fig,axes=plt.subplots(2,1,figsize=(8,7),layout="constrained")
    for ax,region in zip(axes,("RC","ET")):
        r=[v for v in rows if v["region"]==region]
        pooled=sorted((v for v in r if v["fold"]=="pooled"),key=lambda v:float(v["upper_inclusive"]))
        for v in pooled:
            peers=[x for x in r if x["fold"]!="pooled" and x["upper_inclusive"]==v["upper_inclusive"]]
            for k in ("detected","eligible"):
                assert sum(int(x[k]) for x in peers)==int(v[k])
        pts=[v for v in pooled if int(v["eligible"])]
        x=[float(v["median_volume_mm3"]) for v in pts]
        y=[int(v["detected"])/int(v["eligible"]) for v in pts]
        ax.plot(x,y,"o-",color="#236780");ax.set_xscale("log");ax.set_ylim(-.03,1.08)
        ax.set_title(region);ax.set_ylabel("Detection fraction")
        ax.set_xlabel("Median volume in bin (template mm³; log scale)")
        ax.grid(axis="y",alpha=.22)
    fig.savefig(folder/"released_detection_curves.pdf");plt.close(fig)

if __name__=="__main__":
    render(Path(__file__).resolve().parent)
