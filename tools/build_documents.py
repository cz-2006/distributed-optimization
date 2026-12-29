"""从 Markdown 或已登记的手改 LaTeX 生成独立文档和完整报告。

源码与矢量图保存在 docs/latex；在该目录用 XeLaTeX 编译任一主文件，
也可传入 --tectonic 路径进行本地编译。已登记的手改 LaTeX 优先于 Markdown。
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
TEX=ROOT/'docs/latex'

PREAMBLE=r'''\documentclass[UTF8,fontset=none,zihao=5,a4paper]{ctexart}
\usepackage[margin=20mm]{geometry}
\usepackage{amsmath,amssymb,mathtools,graphicx,booktabs,longtable,array,calc,adjustbox}
\usepackage{xurl}
\usepackage[colorlinks=true,linkcolor=blue,urlcolor=blue]{hyperref}
\usepackage{fancyhdr}
\usepackage{needspace}
\IfFontExistsTF{SimSun}{%
  \setCJKmainfont[BoldFont=SimHei,ItalicFont=KaiTi]{SimSun}
  \setCJKsansfont{Microsoft YaHei}
  \setCJKmonofont{FangSong}
}{%
  \setCJKmainfont[BoldFont=FandolSong-Bold.otf,ItalicFont=FandolKai-Regular.otf]{FandolSong-Regular.otf}
  \setCJKsansfont[BoldFont=FandolHei-Bold.otf]{FandolHei-Regular.otf}
  \setCJKmonofont{FandolFang-Regular.otf}
}
\IfFontExistsTF{Times New Roman}{\setmainfont{Times New Roman}}{\setmainfont{TeX Gyre Termes}}
\IfFontExistsTF{Consolas}{\setmonofont{Consolas}}{\setmonofont{Latin Modern Mono}}
\AtBeginDocument{\zihao{-5}}
\linespread{1.18}
\setlength{\parindent}{2em}
\setlength{\parskip}{0.25em}
\setlength{\emergencystretch}{3em}
\setlength{\LTpre}{8pt}
\setlength{\LTpost}{8pt}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.15}
\providecommand{\tightlist}{\setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}}
\providecommand{\pandocbounded}[1]{\begin{adjustbox}{max width=\linewidth,max totalheight=.62\textheight}#1\end{adjustbox}}
\pagestyle{fancy}
\fancyhf{}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0pt}
\hypersetup{pdfauthor={},pdflang={zh-CN}}
\ctexset{section={format=\Large\bfseries},subsection={format=\large\bfseries},subsubsection={format=\normalsize\bfseries}}
\author{}
\date{}
'''


def latex_body(markdown):
    # 原报告的二级标题作为独立文档的一级节标题，保留更细的层级。
    markdown=re.sub(r'^(#{2,}) ',lambda m:m[1][1:]+' ',markdown,flags=re.M)
    body=subprocess.run(['pandoc','--from=markdown-implicit_figures+tex_math_dollars','--to=latex','--wrap=none','--top-level-division=section'],
                        input=markdown,encoding='utf-8',capture_output=True,check=True).stdout
    # aligned 伪代码保持逐行编号，宽度超出正文时等比例缩放。
    def display(m):
        inner=m[1].strip()
        if r'\begin{aligned}' in inner:
            return '\\par\\noindent\\begin{minipage}{\\linewidth}\\centering\n'+r'\begin{adjustbox}{max width=\linewidth}$\displaystyle '+inner+r'$\end{adjustbox}'+'\n\\end{minipage}\\par\n'
        return m[0]
    body=re.sub(r'\\\[([\s\S]*?)\\\]',display,body)
    # 路径允许在斜线等位置换行；保留源文件中可复制的实际名称。
    body=re.sub(r'\\texttt\{([^{}]+)\}',lambda m:r'\path{'+m[1].replace(r'\_','_')+'}' if '/' in m[1] else m[0],body)
    # 当前各表都很短，将表头、全部数据行及底线作为一个不可拆分的整体。
    def tabular(m):
        table=m[0].replace(r'\begin{longtable}[]',r'\begin{tabular}')
        table=table.replace(r'\endhead','').replace(r'\endlastfoot','')
        table=table.replace(r'\bottomrule\noalign{}','',1)
        table=table.replace(r'\end{longtable}',r'\bottomrule\end{tabular}')
        return '\\par\\noindent\\begin{minipage}{\\linewidth}\\centering\\small\n'+r'\begin{adjustbox}{max width=\linewidth}'+table+r'\end{adjustbox}'+'\n\\end{minipage}\\par\n'
    body=re.sub(r'\\begin\{longtable\}[\s\S]*?\\end\{longtable\}',tabular,body)
    # 算法标题、输入输出及伪代码保持在同一页，避免读者跨页寻找定义。
    headings=list(re.finditer(r'\\(?:section|subsection|subsubsection)\{',body))
    for index in range(len(headings)-1,-1,-1):
        h=headings[index]
        if not body[h.start():].startswith(r'\subsubsection{'):continue
        end=headings[index+1].start() if index+1<len(headings) else len(body)
        block=body[h.start():end]
        cut=block.rfind(r'\end{minipage}\par')
        if cut<0:continue
        cut+=len(r'\end{minipage}\par')
        body=body[:h.start()]+'\\par\\noindent\\begin{minipage}{\\linewidth}\n'+block[:cut]+'\n\\end{minipage}\\par\n'+block[cut:]+body[end:]
    return body


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tectonic',type=Path)
    p.add_argument('--pymupdf-path',type=Path)
    args=p.parse_args()
    if args.pymupdf_path:sys.path.insert(0,str(args.pymupdf_path.resolve()))
    import pymupdf
    TEX.mkdir(parents=True,exist_ok=True);(TEX/'figures').mkdir(exist_ok=True)
    (TEX/'preamble.tex').write_text(PREAMBLE,encoding='utf-8')
    manifests={}
    manual_path=TEX/'manual_sources.json'
    manual=json.loads(manual_path.read_text(encoding='utf-8')) if manual_path.exists() else {}
    for topic,folder in [('1f','1f-proximal-gradient'),('2d','2d-linear-programming-simplex-methods')]:
        if topic in manual:
            from import_hand_edited_tex import import_source
            source=Path(manual[topic]['source'])
            if not source.is_absolute():source=ROOT/source
            imported,_=import_source(source,topic)
            manifests.update(imported)
            continue
        path=ROOT/folder/'project_report.md';source=path.read_text(encoding='utf-8')
        title,rest=source.split('\n',1);title=title.removeprefix('# ').strip()
        intro,content=rest.strip().split('## 算法描述',1)
        algorithm,performance=('## 算法描述'+content).split('## 性能评估',1)
        for relative in re.findall(r'!\[[^\]]*\]\(([^)]+)\)',source):
            target=topic+'-'+Path(relative).stem+'.pdf'
            original=(path.parent/relative).with_suffix('.pdf')
            if original.exists():
                shutil.copy2(original,TEX/'figures'/target)
            else:
                image=pymupdf.open(path.parent/relative)
                pdf=pymupdf.open('pdf',image.convert_to_pdf())
                pdf.save(TEX/'figures'/target);pdf.close();image.close()
            algorithm=algorithm.replace(']('+relative+')','](figures/'+target+')')
            performance=performance.replace(']('+relative+')','](figures/'+target+')')
        perf_intro=('本部分评估分布式 ISTA 与 FISTA 在固定合成 Lasso 实例上的性能。算法更新与停止证书见同选题的算法描述文档。' if topic=='1f' else
                    '本部分比较并行完整定价与部分定价在固定资源分配实例上的性能。换基流程与质量指标见同选题的算法描述文档。')
        pieces={'algorithm':(title+'：算法描述',intro.strip()+'\n\n'+algorithm),
                'performance':(title+'：性能评估',perf_intro+'\n\n## 性能评估'+performance),
                'report':(title,intro.strip()+'\n\n'+algorithm+'\n\n## 性能评估'+performance)}
        for kind,(document_title,markdown) in pieces.items():
            name=f'{topic}_{kind}'
            tex=r'\input{preamble.tex}'+'\n'+r'\begin{document}'+'\n'+r'{\centering\Large\bfseries '+document_title+r'\par}'+'\n\\vspace{1em}\n'+latex_body(markdown)+'\n'+r'\end{document}'+'\n'
            (TEX/(name+'.tex')).write_text(tex,encoding='utf-8')
            manifests[name]={'source':path.relative_to(ROOT).as_posix(),'kind':kind,'title':document_title}
    (TEX/'documents.json').write_text(json.dumps(manifests,ensure_ascii=False,indent=2),encoding='utf-8')
    if args.tectonic:
        engine=args.tectonic.resolve();output=ROOT/'output/pdf';output.mkdir(parents=True,exist_ok=True)
        for name in manifests:
            cmd=[str(engine),'--keep-logs','--outdir',str(output),name+'.tex']
            r=subprocess.run(cmd,cwd=TEX,capture_output=True,text=True,encoding='utf-8',errors='replace')
            logs=ROOT/'results/document-build';logs.mkdir(parents=True,exist_ok=True)
            (logs/(name+'.build.txt')).write_text(r.stdout+'\n'+r.stderr,encoding='utf-8')
            if (output/(name+'.log')).exists():shutil.move(str(output/(name+'.log')),str(logs/(name+'.log')))
            print(name,'exit=',r.returncode,flush=True)
            if r.returncode:raise RuntimeError((r.stdout+'\n'+r.stderr)[-5000:])
    print('LaTeX sources: '+str(TEX),flush=True)


if __name__=='__main__':main()
