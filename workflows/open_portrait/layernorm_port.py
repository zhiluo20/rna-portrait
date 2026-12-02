"""Prospective local FP32 LayerNorm arithmetic port. No Torch import or global patch."""
import math,hashlib,json
PORT_PATHS=('blocks.0.qnorm','blocks.0.knorm','blocks.0.snorm','blocks.0.ff.0','norm')
PORT_POLICY={'candidate_id':'PROSPECTIVE_EXPLICIT_FP32_LAYERNORM_V89_006','status':'prospective_not_numerically_accepted','module_paths':list(PORT_PATHS),'normalized_shape':[96],'eps':1e-5,'variance':'mean(centered**2), unbiased=False','arithmetic_dtype':'float32','affine':'original weight and bias Parameter objects','native_LayerNorm_kernel_claimed':False,'parameters':946561,'source_scope_or_scientific_criteria_changed':False,'full_dry_conditions':60,'full_export_probes':30,'primitive_cases':['affine96','zero_variance96','noncontiguous96'],'CPU_legacy_native_unchanged':True}
def stable_class(torch):
 class StableLayerNorm(torch.nn.LayerNorm):
  def forward(self,input):
   if input.dtype!=torch.float32:raise TypeError('explicit LayerNorm port requires FP32 input')
   shape=tuple(self.normalized_shape)
   if not shape or tuple(input.shape[-len(shape):])!=shape:raise ValueError('original LayerNorm trailing normalized_shape')
   for parameter in (self.weight,self.bias):
    if parameter is not None and parameter.dtype!=torch.float32:raise TypeError('explicit LayerNorm affine requires FP32')
   dims=tuple(range(input.ndim-len(shape),input.ndim))
   mean=input.mean(dim=dims,keepdim=True)
   centered=input-mean
   variance=(centered*centered).mean(dim=dims,keepdim=True)
   result=centered*torch.rsqrt(variance+self.eps)
   if self.weight is not None:result=result*self.weight
   if self.bias is not None:result=result+self.bias
   return result
 return StableLayerNorm
def _tensor_sha(x,torch):
 raw=x.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()
 return hashlib.sha256(json.dumps([str(x.dtype),list(x.shape)]).encode()+b'\0'+raw).hexdigest()
def _state(model,torch):return {n:_tensor_sha(v,torch)for n,v in model.state_dict().items()}
def _digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def _rng(torch):return torch.get_rng_state().clone(),[x.clone()for x in torch.cuda.get_rng_state_all()]
def _same_rng(a,b,torch):return torch.equal(a[0],b[0])and len(a[1])==len(b[1])and all(torch.equal(x,y)for x,y in zip(a[1],b[1]))
def install(model,torch):
 native={n:m for n,m in model.named_modules()if isinstance(m,torch.nn.LayerNorm)}
 if set(native)!=set(PORT_PATHS)or any(type(m)is not torch.nn.LayerNorm for m in native.values()):raise RuntimeError('exact five original native LayerNorm modules required')
 if sum(p.numel()for p in model.parameters())!=946561:raise RuntimeError('original model parameter count')
 for n,m in native.items():
  if tuple(m.normalized_shape)!=(96,)or m.eps!=1e-5 or m.elementwise_affine is not True or m.weight is None or m.bias is None or list(m.named_buffers(recurse=False)):raise RuntimeError('original LayerNorm shape/epsilon/affine contract')
 before=_state(model,torch);ids={n:id(p)for n,p in model.named_parameters()};rng_before=_rng(torch);config=dict(vars(model.config));cls=stable_class(torch)
 for path,old in native.items():
  replacement=cls.__new__(cls);torch.nn.Module.__init__(replacement)
  replacement.normalized_shape=tuple(old.normalized_shape);replacement.eps=old.eps;replacement.elementwise_affine=old.elementwise_affine
  replacement.register_parameter('weight',old.weight);replacement.register_parameter('bias',old.bias);replacement.training=old.training
  parent,_,name=path.rpartition('.');owner=model.get_submodule(parent)if parent else model;setattr(owner,name,replacement)
 after=_state(model,torch);rng_after=_rng(torch)
 if before!=after or ids!={n:id(p)for n,p in model.named_parameters()}or sum(p.numel()for p in model.parameters())!=946561 or dict(vars(model.config))!=config or not _same_rng(rng_before,rng_after,torch):raise RuntimeError('LayerNorm port altered original state/keys/parameters/config/RNG')
 found={n:m for n,m in model.named_modules()if isinstance(m,torch.nn.LayerNorm)}
 if set(found)!=set(PORT_PATHS)or not all(type(m)is cls for m in found.values()):raise RuntimeError('incomplete local LayerNorm port')
 metadata={'candidate_id':PORT_POLICY['candidate_id'],'implementation':'explicit_FP32_mean_centered_population_second_moment_rsqrt_original_eps_affine','module_paths':list(PORT_PATHS),'eps_by_module':{n:m.eps for n,m in found.items()},'state_dict_keys':list(before),'state_dict_sha256_before':_digest(before),'state_dict_sha256_after':_digest(after),'state_dict_keys_and_raw_values_exact':True,'original_Parameter_objects_exact':True,'parameter_count':946561,'original_config_exact':True,'CPU_GPU_RNG_exact':True,'native_LayerNorm_kernel_used':False,'incoming_outgoing_LN_gradient_hooks':'not_installed_no_evidence','phase':'after_original_load_state_dict_before_any_forward'}
 model.layernorm_arithmetic_port=metadata
 return metadata
def scalar_reference(rows,weight,bias,upstream,eps):
 """Independent nonbiological CPU scalar mathematics and analytic population-LN derivative."""
 n=len(weight);ys=[];dx=[];dw=[0.]*n;db=[0.]*n
 for row,up in zip(rows,upstream):
  mean=sum(row)/n;z=[x-mean for x in row];var=sum(x*x for x in z)/n;r=1/math.sqrt(var+eps);g=[u*w for u,w in zip(up,weight)];gm=sum(g)/n;gz=sum(a*b for a,b in zip(g,z))/n
  ys.append([a*r*w+b for a,w,b in zip(z,weight,bias)]);dx.append([r*(a-gm-b*r*r*gz)for a,b in zip(g,z)])
  for i in range(n):dw[i]+=up[i]*z[i]*r;db[i]+=up[i]
 return {'outputs':ys,'input_gradients':dx,'weight_gradients':dw,'bias_gradients':db}
def primitive_fixtures():
 n=96;w=[1+(i%5)/8 for i in range(n)];b=[(i%7-3)/9 for i in range(n)];up=[[(i%11-5)/13 for i in range(n)],[(i%9-4)/17 for i in range(n)]];rows=[[(i*7%31-15)/10 for i in range(n)],[(i*11%37-18)/12 for i in range(n)]]
 return [{'name':'affine96','rows':rows,'weight':w,'bias':b,'upstream':up,'noncontiguous':False},{'name':'zero_variance96','rows':[[3.]*n,[-2.]*n],'weight':w,'bias':b,'upstream':up,'noncontiguous':False},{'name':'noncontiguous96','rows':rows,'weight':w,'bias':b,'upstream':up,'noncontiguous':True}]
def primitive_gpu_proof(torch):
 from numeric_diagnostics import NumericComparisonError,tensor_metadata
 before=_rng(torch);records=[];cls=stable_class(torch)
 for case in primitive_fixtures():
  reference=scalar_reference(case['rows'],case['weight'],case['bias'],case['upstream'],1e-5)
  layer=cls((96,),eps=1e-5,elementwise_affine=True).to(device='cuda:0',dtype=torch.float32)
  with torch.no_grad():layer.weight.copy_(torch.tensor(case['weight'],device='cuda:0',dtype=torch.float32));layer.bias.copy_(torch.tensor(case['bias'],device='cuda:0',dtype=torch.float32))
  if case['noncontiguous']:
   storage=torch.tensor([[[v,0.]for v in row]for row in case['rows']],device='cuda:0',dtype=torch.float32);x=storage[:,:,0].detach().requires_grad_(True)
  else:x=torch.tensor(case['rows'],device='cuda:0',dtype=torch.float32,requires_grad=True)
  up=torch.tensor(case['upstream'],device='cuda:0',dtype=torch.float32);output=layer(x);(output*up).sum().backward()
  actual={'outputs':output,'input_gradients':x.grad,'weight_gradients':layer.weight.grad,'bias_gradients':layer.bias.grad};errors={}
  for name,value in actual.items():
   expected=torch.tensor(reference[name],device='cuda:0',dtype=torch.float32)
   if not bool(torch.isfinite(value).all())or not torch.allclose(value,expected,atol=3e-5,rtol=1e-4,equal_nan=False):raise NumericComparisonError({'scope':'nonbiological_LayerNorm_primitive','case':case['name'],'metric':name,'actual':tensor_metadata(value,torch),'reference':tensor_metadata(expected,torch),'acceptance_remains_failed':True})from None
   errors[name]=float((value-expected).abs().max())
  if case['noncontiguous']and x.is_contiguous():raise RuntimeError('noncontiguous primitive fixture lost layout')
  records.append({'case':case['name'],'all_passed':True,'shape':[2,96],'noncontiguous':not x.is_contiguous(),'errors':errors,'all_finite':True})
 if not _same_rng(before,_rng(torch),torch):raise RuntimeError('nonbiological primitive altered RNG')
 return {'candidate_id':PORT_POLICY['candidate_id'],'all_passed':True,'cases':records,'reference':'independent_CPU_scalar_population_LayerNorm_and_analytic_derivatives','atol':3e-5,'rtol':1e-4,'equal_nan':False,'optimizer_steps':0,'RNG_unchanged':True,'source_model_forward_backward_calls':0,'primitive_forward_backward_cases':3,'not_full_grid_acceptance':True}
