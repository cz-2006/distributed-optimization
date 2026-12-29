"""核对新交付物与原始记录的对应关系；不运行求解器。"""
import hashlib
import json
from pathlib import Path
import re
import subprocess
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parents[1]


def main():
    observations=[]
    for name in ['ConvergenceComparisonTest','ParallelScalingTest']:
        path=ROOT/'output/excel'/f'{name}.xlsx';wb=load_workbook(path,read_only=True,data_only=False)
        for topic,count in [('1f',2286),('2d',3990)]:
            runs=wb[topic+'_Runs'];history=wb[topic+'_History']
            assert runs.max_row-1==36 and history.max_row-1==count
            headers=next(runs.values);records=[dict(zip(headers,r)) for r in list(runs.values)[1:]]
            assert len({r['run_id'] for r in records})==36
            for record in records:
                raw=json.loads((ROOT/record['source_file']).read_text(encoding='utf-8'))
                assert record['status']==raw['status'] and record['verification.passed']==raw['verification']['passed']
        sources=wb['来源文件'];rows=list(sources.values);keys=rows[0]
        for row in rows[1:]:
            values=dict(zip(keys,row));source=ROOT/values['source_file']
            assert hashlib.sha256(source.read_bytes()).hexdigest()==values['sha256']
        observations.append({'file':path.relative_to(ROOT).as_posix(),'runs':72,'checkpoints':6276})
        wb.close()
    wb=load_workbook(ROOT/'output/excel/FunctionalTest.xlsx',read_only=True,data_only=False)
    rows=list(wb['Tests'].values);keys=rows[0];tests=[dict(zip(keys,row)) for row in rows[1:]]
    assert len(tests)==14 and all(t['status']=='passed' for t in tests)
    wb.close()
    # 分题表保留原始记录。预算测试在原日志中同时验证两题，故两表都收录该用例。
    for topic in ('1f','2d'):
        for kind in ('FunctionalTest','ConvergenceComparisonTest','ParallelScalingTest'):
            script=Path('experiments/standalone')/topic/(kind+'.py')
            book=Path('output/excel')/topic/(kind+'.xlsx')
            assert (ROOT/script).is_file()
            for part in ('performance','report'):
                tex=(ROOT/'docs/latex'/f'{topic}_{part}.tex').read_text(encoding='utf-8')
                assert script.as_posix() in tex and book.as_posix() in tex
            combined=load_workbook(ROOT/'output/excel'/book.name,read_only=True)
            split=load_workbook(ROOT/book,read_only=True)
            if kind=='FunctionalTest':
                original=list(combined['Tests'].values)
                col=original[0].index('test_name')
                prefixes=('test_lasso_',) if topic=='1f' else ('test_simplex_','test_partial_')
                expected=[r for r in original[1:] if r[col].startswith(prefixes) or r[col]=='test_budget_limits_are_reported']
                assert list(split['Tests'].values)==[original[0],*expected]
                counts={'test_records':len(expected)}
            else:
                for suffix in ('_Runs','_History'):
                    sheet=topic+suffix
                    assert list(split[sheet].values)==list(combined[sheet].values),sheet
                counts={'runs':split[topic+'_Runs'].max_row-1,'checkpoints':split[topic+'_History'].max_row-1}
            observations.append({'file':book.as_posix(),**counts})
            combined.close()
            split.close()
    # 正式原始数据、算法与实验配置保持原提交内容，不以本次整理的结果替换。
    immutable=['1f-proximal-gradient/lasso.py','2d-linear-programming-simplex-methods/revised_simplex.py',
               'experiments/synthetic.json','results/synthetic-formal/runs','results/synthetic-formal/metadata.json',
               'results/synthetic-formal/summary.csv','results/synthetic-formal/summary.json']
    if (ROOT/'.git').exists():
        subprocess.run(['git','diff','--exit-code','HEAD','--',*immutable],cwd=ROOT,check=True,capture_output=True)
    source_files=[]
    for name in immutable:
        path=ROOT/name
        source_files.extend(sorted(path.rglob('*')) if path.is_dir() else [path])
    hashes={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files if p.is_file()}
    if not (ROOT/'.git').exists():
        baseline=json.loads((ROOT/'output/delivery_verification.json').read_text(encoding='utf-8'))
        assert hashes==baseline['source_sha256']
    for name in ['1f_algorithm','1f_performance','2d_algorithm','2d_performance','1f_report','2d_report']:
        source=ROOT/'docs/latex'/(name+'.tex');pdf=ROOT/'output/pdf'/(name+'.pdf')
        assert source.exists() and pdf.read_bytes().startswith(b'%PDF')
        text=source.read_text(encoding='utf-8')
        for figure in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',text):
            assert (source.parent/figure).exists(),figure
        log=ROOT/'results/document-build'/(name+'.log')
        if log.exists():
            assert not re.search(r'Overfull \\[hv]box|Missing character|Undefined control sequence',log.read_text(encoding='utf-8',errors='replace'))
    for path in [ROOT/'README.md',ROOT/'SUBMISSION_CHECKLIST.md']:
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if '://' not in target:assert (path.parent/target).exists(),target
    result={'formal_runs_unchanged':72,'formal_checkpoints':6276,'functional_tests_passed':14,
            'solvers_and_config_unchanged':True,'latex_main_files':6,'excel_exports':observations,'source_sha256':hashes}
    destination=ROOT/'output/delivery_verification.json'
    destination.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='source_sha256'},ensure_ascii=True),flush=True)


if __name__=='__main__':main()
