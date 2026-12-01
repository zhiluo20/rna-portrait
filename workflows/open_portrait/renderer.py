"""Append displayed-value reading tags to old sealed GEO facts; preserve zero/groups."""
from typed_evidence import tags
OLD_HEADER='gene\trank\tz\tmeasured_zero\n'
NEW_HEADER='gene\trank\tz\tmeasured_zero\twithin_sample_rank_band\tsource_reference_direction\n'
GROUP_MARKER='\nunnamed groups:'

def render(old_prompt,question):
 if old_prompt.count(OLD_HEADER)!=1:raise ValueError('Expected one exact GEO table header')
 old_payload=old_prompt.split(OLD_HEADER,1)[1]
 if GROUP_MARKER in old_payload:
  body,group_tail=old_payload.split(GROUP_MARKER,1);groups=GROUP_MARKER+group_tail
 else:body=old_payload;groups=''
 typed=[];facts=[];projection=[]
 for line in body.splitlines(keepends=True):
  ending='\n' if line.endswith('\n') else '';content=line[:-1] if ending else line
  if not content or content=='(no measurements supplied)':typed.append(line);projection.append(line);continue
  cells=content.split('\t')
  if len(cells)!=4 or cells[3] not in {'0','1'}:raise ValueError('Original gene/rank/z/zero columns required')
  gene,rank,z,zero=cells;band,direction=tags(rank,z)
  typed.append(content+'\t'+band+'\t'+direction+ending);projection.append('\t'.join(cells)+ending)
  facts.append({'row_1based':len(facts)+1,'gene':gene,'shown_rank':rank,'shown_z':z,'measured_zero':zero,'within_sample_rank_band':band,'source_reference_direction':direction})
 reconstructed=OLD_HEADER+''.join(projection)+groups
 assert reconstructed==OLD_HEADER+old_payload
 if groups:
  lines=groups.strip().splitlines();assert len(lines)==9
  for k,line in enumerate(lines[1:],1):
   label,indices=line.split('\t');assert label==f'slot_{k}'
   if indices!='[]':
    positions=[int(x) for x in indices.split(',')];assert len(set(positions))==len(positions) and all(1<=x<=len(facts) for x in positions)
 return question+NEW_HEADER+''.join(typed)+groups,facts,{'old_payload':OLD_HEADER+old_payload,'reconstructed_old_payload':reconstructed,'group_block':groups,'old_table_body':body,'typed_table_body':''.join(typed)}
