"""Deterministic displayed-value tags. Standard library; no biology or model inputs."""
from decimal import Decimal
COLUMNS=['gene','rank','z','within_sample_rank_band','source_reference_direction']

def tags(rank_text,z_text):
 rank=Decimal(rank_text);z=Decimal(z_text)
 if not rank.is_finite() or not z.is_finite() or not Decimal('0')<=rank<=Decimal('1'):raise ValueError('Invalid displayed numeric value')
 band='UPPER_DECILE' if rank>=Decimal('0.90') else 'OUTSIDE_UPPER_DECILE'
 direction='POSITIVE' if z>0 else 'NEGATIVE' if z<0 else 'ZERO_AT_DISPLAY_PRECISION'
 return band,direction

def append_tags(original_table):
 lines=original_table.split('\n')
 if lines[0]!='gene\trank\tz':raise ValueError('Exact old first3column header required')
 result=['\t'.join(COLUMNS)];ledger=[]
 if lines[1:]==['(no measurements supplied)']:
  result.append(lines[1])
 else:
  for i,line in enumerate(lines[1:]):
   bits=line.split('\t')
   if len(bits)!=3:raise ValueError('Exactly3old columns required')
   gene,rank_text,z_text=bits;band,direction=tags(rank_text,z_text)
   result.append(line+'\t'+band+'\t'+direction)
   ledger.append({'gene_position':i,'gene':gene,'shown_rank':rank_text,'shown_z':z_text,'within_sample_rank_band':band,'source_reference_direction':direction,'hidden_fullprecision_used':False})
 typed='\n'.join(result)
 projected='\n'.join('\t'.join(line.split('\t')[:3]) for line in typed.split('\n'))
 if projected!=original_table:raise ValueError('First3column byte identity failed')
 return typed,ledger

def synthetic_checks():
 cases=[('0.899','0.01',('OUTSIDE_UPPER_DECILE','POSITIVE')),('0.900','-0.01',('UPPER_DECILE','NEGATIVE')),('1.000','0.00',('UPPER_DECILE','ZERO_AT_DISPLAY_PRECISION')),('0.000','-0.00',('OUTSIDE_UPPER_DECILE','ZERO_AT_DISPLAY_PRECISION')),('0.899','99.99',('OUTSIDE_UPPER_DECILE','POSITIVE'))]
 for rank,z,expected in cases:assert tags(rank,z)==expected
 old='gene\trank\tz\nA\t0.900\t-0.00\nB\t0.899\t3.01';typed,rows=append_tags(old)
 assert len(rows)==2 and rows[0]['within_sample_rank_band']=='UPPER_DECILE' and rows[1]['source_reference_direction']=='POSITIVE'
 empty,rows=append_tags('gene\trank\tz\n(no measurements supplied)');assert not rows and empty.endswith('(no measurements supplied)')
 return {'passed':True,'checks':['Decimal0.90displaythreshold','bandindependentofzsign/magnitude','positive/negative/displayzero','negativezerotreatedasdisplayzero','exactfirst3columnprojection','emptycontrolnoartificialrows'],'new_biological_information':False}
