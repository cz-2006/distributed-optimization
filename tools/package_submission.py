"""生成可直接上传 Overleaf 的源码包，以及学号姓名命名的离线提交目录。

个人信息由 submission/student.json 或命令行提供；未填写时明确保留占位，
不猜测姓名、学号或邮箱。只打包必要代码、原始结果、报告与矢量图。
"""
import argparse
import json
from pathlib import Path
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[1]


def copy_tree(source,destination):
    shutil.copytree(source,destination,dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('__pycache__','.pytest_cache','*.pyc','*.log','*.build.txt'))


def archive(directory,destination,prefix=''):
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for p in sorted(directory.rglob('*')):
            if p.is_file():z.write(p,Path(prefix)/p.relative_to(directory))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--student-id');p.add_argument('--name');p.add_argument('--email')
    a=p.parse_args();settings=ROOT/'submission/student.json'
    if settings.exists():data=json.loads(settings.read_text(encoding='utf-8'))
    else:data={'student_id':None,'name':None,'email':None}
    for key,value in [('student_id',a.student_id),('name',a.name),('email',a.email)]:
        if value:data[key]=value
    complete=all(data.values())
    if complete:
        if any(c in data['student_id']+data['name'] for c in '<>:"/\\|?*'):p.error('学号、姓名不能包含路径字符。')
        if '@' not in data['email']:p.error('请输入有效的邮箱地址。')
    settings.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    name=data['student_id']+data['name'] if complete else '学号姓名_待填写'
    destination=ROOT/'submission'/name;destination.mkdir(parents=True,exist_ok=True)
    for directory in ['1f-proximal-gradient','2d-linear-programming-simplex-methods','common','experiments','tests','tools','docs/latex','output/pdf','output/excel','results/synthetic-formal','results/functional','results/pilot-medium','results/pilot-medium-calibration']:
        copy_tree(ROOT/directory,destination/directory)
    for filename in ['README.md','requirements.txt','requirements-artifacts.txt','run_experiments.py','run_pilot.py','analyze_experiments.py','analyze_costs.py','plot_comparisons.py','plot_diagnostics.py','plot_worker_views.py','merge_report_figures.py','replot_pilots.py','SUBMISSION_CHECKLIST.md','PILOT_REPORT.md','PROJECT_LOG.md']:
        if (ROOT/filename).exists():shutil.copy2(ROOT/filename,destination/filename)
    manual_manifest=ROOT/'docs/latex/manual_sources.json'
    if manual_manifest.exists():
        for record in json.loads(manual_manifest.read_text(encoding='utf-8')).values():
            source=Path(record['source'])
            if not source.is_absolute():source=ROOT/source
            if source.is_relative_to(ROOT):
                target=destination/source.relative_to(ROOT);target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(source,target)
    (destination/'email.txt').write_text(data['email']+'\n' if complete else '待填写：请写入用于接收教师反馈的邮箱地址。\n',encoding='utf-8')
    archive(ROOT/'docs/latex',ROOT/'output/overleaf_sources.zip')
    shutil.copy2(ROOT/'output/overleaf_sources.zip',destination/'overleaf_sources.zip')
    shutil.copy2(ROOT/'output/overleaf_sources.zip',destination/'output/overleaf_sources.zip')
    if (ROOT/'output/delivery_verification.json').exists():
        shutil.copy2(ROOT/'output/delivery_verification.json',destination/'output/delivery_verification.json')
    archive(destination,ROOT/'submission/course_project_submission.zip',name)
    print('submission='+str(destination),flush=True)
    print('personal_information_complete='+str(complete),flush=True)


if __name__=='__main__':main()
