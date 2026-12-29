"""功能测试：运行现有 pytest 用例，保存真实 JUnit、日志与 Excel 记录。

包含 Lasso 解析解、独立 HiGHS 对照、定价边界和预算状态测试。
统计测试的人工样例仅检查统计逻辑，不计入正式算法性能实验。
"""
import argparse
import datetime
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET
from support import ROOT,digest,export_workbook

INPUTS={
 'test_lasso_orthogonal_closed_form':'A=sqrt(4)I4，b=[3,-2,0.1,0]，lambda=0.2；ISTA/FISTA，P=2；软阈值解析解。',
 'test_lasso_correlated_certificate_and_methods':'Lasso (n,d)=(180,20)，seed=13，P=1/2，initial_L=0.01；证书、回溯与方法一致性。',
 'test_simplex_matches_independent_highs':'LP (m,n)=(12,70)，seed=3/9，完整/部分定价，P=2；与 HiGHS 对照。',
 'test_partial_searches_later_blocks_and_can_reenter_old_basis_column':'A=[1,1,1]，b=[2]，c=[1,-2,0]，基[2]，K=4；后续块及空块。',
 'test_budget_limits_are_reported':'Lasso (50,8) 时间预算零；LP (5,20) 换基预算零；检查状态。',
 'test_partial_resets_coverage_after_pivot':'两约束四列手工 LP，b=[1,1]，K=4；检查换基后重新扫描。',
 'test_mixed_success_has_no_success_only_median_or_speedup':'人工统计样例：三次中一次未达标。',
 'test_target_uses_first_certificate_and_ratio_of_medians':'人工统计样例：首次达标后误差回升，核对首次时间及中位数比值。',
 'test_incomplete_repetitions_are_not_a_complete_configuration':'人工统计样例：计划三次只完成两次。',
}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,default=ROOT/'output/excel/FunctionalTest.xlsx')
    p.add_argument('--reuse-junit',type=Path,help='只导出已有 JUnit，不运行测试')
    a=p.parse_args();code=0
    if a.reuse_junit:junit=a.reuse_junit
    else:
        log=ROOT/'results/functional'/datetime.datetime.now().strftime('%Y%m%d-%H%M%S')
        log.mkdir(parents=True,exist_ok=False);junit=log/'pytest.xml'
        env=os.environ.copy();env['PYTEST_DISABLE_PLUGIN_AUTOLOAD']='1'
        cmd=[sys.executable,'-m','pytest','tests','-q','-p','no:cacheprovider','--junitxml',str(junit)]
        r=subprocess.run(cmd,cwd=ROOT,env=env,capture_output=True,text=True,encoding='utf-8',errors='replace')
        code=r.returncode;(log/'pytest.log').write_text(r.stdout+'\n'+r.stderr,encoding='utf-8');print(r.stdout,flush=True)
    rows=[]
    for case in ET.parse(junit).iter('testcase'):
        name=case.attrib['name'];status='passed';message=None
        for label in ['failure','error','skipped']:
            item=case.find(label)
            if item is not None:status=label;message=(item.attrib.get('message','')+' '+(item.text or '')).strip()
        rows.append({'test_name':name,'class_name':case.attrib.get('classname',''),
                     'duration_seconds':float(case.attrib.get('time','0')),'status':status,
                     'inputs_and_expected':INPUTS.get(name.split('[')[0],''),'failure_message':message,
                     'data_role':'人工统计逻辑样例' if 'statistics' in case.attrib.get('classname','') else '算法功能测试'})
    sources=[{'source_file':junit.relative_to(ROOT).as_posix() if junit.is_relative_to(ROOT) else str(junit),'sha256':digest(junit)}]
    for f in (ROOT/'tests').glob('test_*.py'):sources.append({'source_file':f.relative_to(ROOT).as_posix(),'sha256':digest(f)})
    export_workbook(a.output,[('实验类型','功能正确性与统计逻辑'),('采集方式','JUnit 的实际测试状态与耗时，不属于正式性能计时。'),
       ('测试输入','详见 tests/ 中的固定输入；参数化组合保留在 test_name。'),
       ('人工样例','统计测试的人工值不属于算法性能观测。')],{'Tests':rows},sources)
    if code:raise SystemExit(code)

if __name__=='__main__':main()
