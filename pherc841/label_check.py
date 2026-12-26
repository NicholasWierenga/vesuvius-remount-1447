"""Compare full fitted inverse and bounded nearest-class sampling on generated markers."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from fast_labels import pull_fitted
from nonlinear_labels import pull_labels

F0=(15121,30469,30469)


class Markers:
    """Generate a distinct synthetic ID at each D0 source address requested."""
    shape=(19400,7703,7703)
    dtype=np.dtype("int64")

    def __getitem__(self,box):
        z,y,x=np.ogrid[box]
        unique=(z*self.shape[1]+y)*self.shape[2]+x
        return np.ma.array(unique,mask=unique%17==1)


def run(model,side=64):
    if not 8<=side<=80:
        raise ValueError("Choose a side of 8 to 80 for this benchmark")
    rows=[]
    for level in (0,2):
        for i,center in enumerate(([.45,.56,.51],[.075,.92,.8],[.62,.21,.25])):
            start=np.floor(np.asarray(F0)*center/(1<<level)).astype(int)-side//2
            args=(Markers(),model,start,(side,)*3)
            kw=dict(image_shape0_zyx=F0,level=level,read_limit=262144)
            begin=perf_counter()
            reference=pull_labels(*args,**kw)
            middle=perf_counter()
            result,stats=pull_fitted(*args,**kw)
            end=perf_counter()
            if not (np.array_equal(reference.valid,result.valid)
                    and np.array_equal(reference.labels,result.labels)):
                raise RuntimeError("Bounded lookup changed at least one class or validity flag")
            rows.append(dict(level=level,example=i,side=side,full_s=middle-begin,
                        fast_s=end-middle,valid=int(np.count_nonzero(result.valid)),
                        source_reads=result.source_reads,different=0,**stats))
            print(level,i,stats.get("direct_fallback"),round(middle-begin,3),
                  round(end-middle,3),flush=True)
    return rows


if __name__=="__main__":
    from model841 import load_model
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model",type=Path,default=Path("model.json"))
    cli.add_argument("--prior",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--side",type=int,default=64)
    opts=cli.parse_args()
    rows=run(load_model(opts.model,opts.prior),opts.side)
    with opts.out.open("x",encoding="utf-8") as f:
        json.dump(rows,f,indent=2,allow_nan=False)
