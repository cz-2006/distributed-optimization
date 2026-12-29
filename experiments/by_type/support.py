"""分类实验共用的读取、复现与 Excel 导出工具。默认只读取既有记录。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def flatten(data, prefix=''):
    result={}
    for key,value in data.items():
        name=f'{prefix}.{key}' if prefix else key
        if isinstance(value,dict):result.update(flatten(value,name))
        elif isinstance(value,list):result[name]=json.dumps(value,ensure_ascii=False,allow_nan=False)
        else:result[name]=value
    return result


GUIDE = {
 'processes':'工作进程数，不包含协调进程。',
 'repetition':'同一固定实例上的计时重复编号。',
 'elapsed_seconds':'检查点时的累计求解耗时，单位秒，包含监测和通信。',
 'time_to_target_seconds':'首次记录达标时间，单位秒；检查点之间不插值。',
 'setup_before_solve_seconds':'数据分片准备与进程启动耗时，单位秒，与求解分别计时。',
 'sample_gradients':'累计样本梯度计算次数，含回溯及质量检查。',
 'forward_products':'各工作进程局部前向乘法次数之和；除以 processes 得到等效次数。',
 'transpose_products':'各工作进程局部转置乘法次数之和；除以 processes 得到等效次数。',
 'priced_columns':'算法定价累计扫描列数，不含额外完整质量检查。',
 'monitor_columns':'质量检查累计扫描列数；与 priced_columns 相加得到总扫描量。',
 'sync_rounds':'累计同步轮数，包含质量检查；一次请求并收齐全部回复计一轮。',
 'numeric_payload_bytes':'累计双向数值载荷，单位字节，不含初始分片、序列化封装与协议头。',
 'relative_gap':'归一化对偶间隙；2d 还需同时满足原始与对偶可行性。',
 'primal_residual':'归一化原始可行性残差。',
 'dual_residual':'归一化对偶可行性残差，通过完整定价或完整扫描覆盖获得。',
 'quality':'2d 原始残差、对偶残差及归一化间隙的最大值。',
 'basis_seconds':'累计基相关耗时，单位秒，含基提取、方向求解、比值检验和分解求解。',
 'pricing_seconds':'累计算法定价耗时，单位秒，含本地计算、通信和汇总。',
 'monitor_seconds':'累计额外质量检查定价耗时，单位秒。',
 'round_wall_seconds':'累计同步阶段耗时，单位秒，包含本地计算。',
 'sampled_peak_rss_bytes':'协调及工作进程的采样 RSS 总和最大值，单位字节。',
 'duration_seconds':'本次单元测试实际耗时，单位秒，不属于正式性能计时。',
}


def table(wb,name,rows):
    sh=wb.create_sheet(name)
    preferred=['run_id','topic','case','method','processes','repetition','iteration','pivots']
    keys=list(dict.fromkeys([k for k in preferred if any(k in r for r in rows)]+sorted({k for r in rows for k in r})))
    if not keys:keys=['说明'];rows=[{'说明':'本次导出范围没有记录。'}]
    sh.append(keys)
    for row in rows:sh.append([row.get(k) for k in keys])
    sh.freeze_panes='A2';sh.auto_filter.ref=sh.dimensions;sh.sheet_view.showGridLines=False
    for cell in sh[1]:
        cell.fill=PatternFill('solid',fgColor='234C68')
        cell.font=Font(name='Microsoft YaHei',size=10,bold=True,color='FFFFFF')
        cell.alignment=Alignment(wrap_text=True,vertical='center')
    sh.row_dimensions[1].height=42
    for i,k in enumerate(keys,1):
        sh.column_dimensions[get_column_letter(i)].width=110 if k=='source_file' else 76 if k=='test_name' else 70 if k in ('note','value','sha256','inputs_and_expected') else 60 if k=='field' else 42 if k=='run_id' else max(17,min(30,len(k)*.85))
    for row in sh.iter_rows(min_row=2):
        for cell in row:
            cell.font=Font(name='Microsoft YaHei',size=10)
            cell.alignment=Alignment(vertical='top',wrap_text=keys[cell.column-1] in ('note','inputs_and_expected','failure_message'))
            if isinstance(cell.value,float):cell.number_format='0.00000000000000E+00' if cell.value and abs(cell.value)<.0001 else '0.00000000000000'
            elif isinstance(cell.value,int) and not isinstance(cell.value,bool):cell.number_format='0'
        lines=max([1]+[(len(str(c.value).encode('utf-8'))//110)+1 for c in row if keys[c.column-1] in ('note','inputs_and_expected','failure_message') and c.value])
        wrapped=any(keys[c.column-1] in ('note','inputs_and_expected','failure_message') and c.value for c in row)
        sh.row_dimensions[row[0].row].height=min(120,max(36 if wrapped else 18,lines*15))


def export_workbook(destination,notes,tables,sources):
    wb=Workbook();wb.remove(wb.active)
    table(wb,'说明',[{'item':k,'note':v} for k,v in notes])
    for name,rows in tables.items():table(wb,name,rows)
    table(wb,'字段说明',[{'field':k,'note':v} for k,v in GUIDE.items()])
    table(wb,'来源文件',sources)
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True);wb.save(destination)
    saved=load_workbook(destination,read_only=True,data_only=False)
    for sh in wb:
        actual=saved[sh.title]
        assert (sh.max_row,sh.max_column)==(actual.max_row,actual.max_column)
        for a,b in zip(sh.iter_rows(values_only=True),actual.iter_rows(values_only=True)):
            for x,y in zip(a,b):
                if isinstance(x,float):assert abs(x-y)<=1e-14*max(abs(x),1e-30),(sh.title,x,y)
                else:assert x==y,(sh.title,x,y)
    saved.close()
    print(str(destination)+': '+', '.join(f'{k}={len(v)}' for k,v in tables.items()),flush=True)


def rerun(destination,topic):
    """在新的独立目录复现原实验配置；不覆盖旧数据。"""
    import numpy as np
    from scipy.optimize import linprog
    from threadpoolctl import threadpool_limits
    import run_experiments as runner
    destination=Path(destination)
    if destination.exists():raise FileExistsError('复现实验目录必须尚不存在。')
    destination.mkdir(parents=True);(destination/'runs').mkdir()
    config=json.loads((ROOT/'experiments/synthetic.json').read_text(encoding='utf-8'))
    jobs=[j for j in runner.schedule(config) if topic=='all' or j['topic']==topic]
    records=[];prepared={};started=time.perf_counter()
    metadata={'config':config,'source_sha256':runner.source_hashes(),'schedule':jobs,
              'created_local':time.strftime('%Y-%m-%d %H:%M:%S %z'),'instances':{}}
    with threadpool_limits(limits=1):
        for job in jobs:
            if time.perf_counter()-started>=config['wall_budget_seconds']:break
            key=job['topic']+'-'+job['case'];section='lasso' if job['topic']=='1f' else 'simplex'
            if key not in prepared:
                dims=config[section]['cases'][job['case']]
                if section=='lasso':
                    prepared[key]=runner.lasso.make_problem(*dims,seed=config['data_seed'],rho=config[section]['rho'])
                    metadata['instances'][key]={'n':dims[0],'d':dims[1]}
                else:
                    data=runner.simplex.make_problem(*dims,seed=config['data_seed'],entries_per_column=config[section]['entries_per_column'])
                    ref=linprog(data[2],A_eq=data[0],b_eq=data[1],method='highs-ds',options={'time_limit':15})
                    if not ref.success:raise RuntimeError(ref.message)
                    prepared[key]=(*data,float(ref.fun))
                    metadata['instances'][key]={'m':dims[0],'n_decisions':dims[1],'reference_objective':float(ref.fun)}
            options={k:v for k,v in config[section].items() if k not in ('cases','rho','entries_per_column')}
            if section=='lasso':
                A,b,lam=prepared[key]
                x,result=runner.lasso.solve(A,b,lam,method=job['method'],processes=job['processes'],**options)
                verification=runner.verify_lasso(A,b,lam,x,result)
            else:
                A,b,c,basis,reference=prepared[key]
                x,result=runner.simplex.solve(A,b,c,basis,pricing=job['method'],processes=job['processes'],**options)
                verification=runner.verify_lp(A,b,c,x,result,reference)
            result.update(job);result['verification']=verification
            result['run_id']='{topic}-{case}-{method}-p{processes}-r{repetition}'.format(**job)
            runner.save_json(destination/'runs'/(result['run_id']+'.json'),result)
            np.savez_compressed(destination/'runs'/(result['run_id']+'.npz'),x=x)
            records.append(result);metadata.update(completed_runs=len(records),complete=len(records)==len(jobs))
            runner.save_json(destination/'metadata.json',metadata);runner.write_summary(destination,records,config)
            if not verification['passed']:raise RuntimeError('独立验证失败，已保存记录。')
    return destination


def performance_main(kind,description):
    p=argparse.ArgumentParser(description=description)
    p.add_argument('--source',type=Path,default=ROOT/'results/synthetic-formal')
    p.add_argument('--output',type=Path)
    p.add_argument('--topic',choices=['all','1f','2d'],default='all')
    p.add_argument('--rerun',action='store_true');p.add_argument('--rerun-dir',type=Path)
    a=p.parse_args()
    if a.rerun and a.rerun_dir is None:p.error('--rerun 必须指定新的 --rerun-dir')
    source=rerun(a.rerun_dir,a.topic) if a.rerun else a.source
    output=a.output or (source/f'{kind}.xlsx' if a.rerun else ROOT/'output/excel'/f'{kind}.xlsx')
    sources=[];tables={}
    for topic in ['1f','2d']:
        if a.topic not in ('all',topic):continue
        runs=[];history=[]
        for path in sorted((source/'runs').glob(topic+'-*.json')):
            raw=json.loads(path.read_text(encoding='utf-8'))
            row=flatten({k:v for k,v in raw.items() if k!='history'})
            row['source_file']=path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path)
            runs.append(row);ids={k:raw[k] for k in ('run_id','topic','case','method','processes','repetition')}
            history.extend({**ids,**flatten(h)} for h in raw['history'])
            sources.append({'source_file':row['source_file'],'sha256':digest(path)})
        if not runs:raise ValueError('没有找到 '+topic+' 原始记录。')
        tables[topic+'_Runs']=runs;tables[topic+'_History']=history
    meta_path=source/'metadata.json'
    if meta_path.exists():
        tables['Metadata']=[{'field':k,'value':v} for k,v in flatten(json.loads(meta_path.read_text(encoding='utf-8'))).items()]
        sources.append({'source_file':meta_path.relative_to(ROOT).as_posix() if meta_path.is_relative_to(ROOT) else str(meta_path),'sha256':digest(meta_path)})
    export_workbook(output,[('实验类型',description),('数据来源','默认导出 2026-11-29 正式实验；实际采集日期见 Metadata。'),
       ('原始值','逐次运行和全部检查点原样导出，保留原字段；未用中位数替代观测值。'),
       ('共享数据','收敛比较和并行扩展性使用同一批 72 次运行，两份表不是独立重复实验。'),
       ('缺失字段','原记录未采集的字段留空。'),
       ('换基扫描量','原始记录为累计扫描量，平均每次换基扫描量为累计量除以换基次数。')],tables,sources)
