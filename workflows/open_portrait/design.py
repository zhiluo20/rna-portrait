"""Prespecified paired training grid and view schedule."""
SEEDS=(11,29,47)
CELLS=(("none_W0","none",False,False),("none_W1","none",True,True))+tuple((k+"_"+n,k,d,m)for k in ("opaque","text")for n,d,m in (("neither",False,False),("direct_only",True,False),("assignment_only",False,True),("both",True,True)))
ARMS=("M","Cint")

def step_recipe(seed,step):
 if seed not in SEEDS or type(step)is not int or not 0<=step<1500:raise ValueError("original seed/step")
 return {"seed":seed,"step":step,"view_genes":8192 if(step+1)%4==0 else 1024,"mask":"full_visible"if(step+1)%4==0 else"original_visible","mask_index":step//4 if(step+1)%4==0 else step}
