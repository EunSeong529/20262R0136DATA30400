import argparse
from last_audit import datasets, OUT, h
from contrast import Contrast, setup, train_views
import numpy as np


def calculate(group):
    setup()
    (OUT/group).mkdir(parents=True,exist_ok=True)
    cases=list(datasets(group,("strict","projected","reference")))
    b=cases[0]
    fit=np.load(h.CACHE/"fit/train_gold.multi_ids.npy")
    net=Contrast(h.SOURCE,b["train"],b["y"],fit)
    for j,(model,mix) in enumerate(train_views(net)):
        for b in cases:
            pred=net.signal(model,mix,b["rows"],b["pos"],b["ids"])
            np.save(OUT/group/(b["name"]+f"_contrast{j}.npy"),pred)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("group",choices=["development","confirmation"])
    calculate(p.parse_args().group)
