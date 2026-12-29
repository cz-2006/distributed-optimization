"""将手改的完整 LaTeX 报告按原有 section 边界拆分，保持正文原样。

完整稿原字节复制到 docs/latex；拆分稿仅调整文档标题和 document 外壳。
记录手改稿来源后，build_documents.py 会优先使用它，避免旧 Markdown 覆盖。
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess

ROOT=Path(__file__).resolve().parents[1]
TEX=ROOT/'docs/latex'


def import_source(source,topic):
    source=Path(source).resolve();data=source.read_bytes();text=data.decode('utf-8-sig')
    matches=list(re.finditer(r'(?m)^\\section\{性能评估\}',text))
    if len(matches)!=1:raise ValueError('手改稿必须且只能包含一个性能评估 section。')
    performance_start=matches[0].start()
    marker=r'\vspace{1em}'
    body_start=text.index(marker)+len(marker)
    document_end=text.rfind(r'\end{document}')
    if not body_start<performance_start<document_end:raise ValueError('文档结构不符合拆分条件。')
    prefix=text[:body_start];suffix=text[document_end:]
    chunks={'algorithm':text[body_start:performance_start],'performance':text[performance_start:document_end]}
    if r'\section{算法描述}' not in chunks['algorithm']:raise ValueError('没有找到算法描述部分。')
    files={}
    for kind,label in [('algorithm','算法描述'),('performance','性能评估')]:
        title_prefix,n=re.subn(r'(\\bfseries\s+)(.*?)(\\par)',
            lambda m:m[1]+m[2]+'：'+label+m[3],prefix,count=1)
        if n!=1:raise ValueError('无法定位文档标题。')
        content=title_prefix+chunks[kind]+suffix
        path=TEX/f'{topic}_{kind}.tex';path.write_bytes(content.encode('utf-8'))
        # 只调整标题，不改写正文，也不添加导言或实验说明。
        got=path.read_bytes().decode('utf-8')
        assert got[len(title_prefix):len(got)-len(suffix)]==chunks[kind]
        files[f'{topic}_{kind}']={'source':source.relative_to(ROOT).as_posix() if source.is_relative_to(ROOT) else str(source),
                                  'kind':kind,'title':re.search(r'\\bfseries\s+(.*?)\\par',title_prefix)[1],
                                  'hand_edited':True}
    full=TEX/f'{topic}_report.tex';full.write_bytes(data)
    assert full.read_bytes()==data
    files[f'{topic}_report']={'source':files[f'{topic}_algorithm']['source'],'kind':'report',
                            'title':re.search(r'\\bfseries\s+(.*?)\\par',prefix)[1],'hand_edited':True}
    # 防止跨章节引用在拆分后静默失效。
    for kind,body in chunks.items():
        labels=set(re.findall(r'\\label\{([^}]+)\}',body))
        references=set(re.findall(r'\\(?:ref|eqref|pageref|autoref)\{([^}]+)\}',body))
        missing=references-labels
        if missing:raise ValueError(f'{kind} 存在跨章节引用，需要人工处理：{missing}')
    return files,hashlib.sha256(data).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True);p.add_argument('--topic',choices=['1f','2d'],required=True)
    p.add_argument('--tectonic',type=Path)
    a=p.parse_args();files,digest=import_source(a.source,a.topic)
    manifest=TEX/'manual_sources.json'
    manual=json.loads(manifest.read_text(encoding='utf-8')) if manifest.exists() else {}
    manual[a.topic]={'source':next(iter(files.values()))['source'],'sha256':digest}
    manifest.write_text(json.dumps(manual,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    documents=TEX/'documents.json'
    metadata=json.loads(documents.read_text(encoding='utf-8')) if documents.exists() else {}
    metadata.update(files);documents.write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    if a.tectonic:
        engine=a.tectonic.resolve();output=ROOT/'output/pdf';logs=ROOT/'results/document-build';logs.mkdir(parents=True,exist_ok=True)
        for name in files:
            result=subprocess.run([str(engine),'--keep-logs','--outdir',str(output),name+'.tex'],cwd=TEX,
                                  capture_output=True,text=True,encoding='utf-8',errors='replace')
            (logs/(name+'.build.txt')).write_text(result.stdout+'\n'+result.stderr,encoding='utf-8')
            if (output/(name+'.log')).exists():shutil.move(str(output/(name+'.log')),str(logs/(name+'.log')))
            print(name,'exit=',result.returncode,flush=True)
            if result.returncode:raise RuntimeError((result.stdout+'\n'+result.stderr)[-5000:])
    print('Source SHA-256: '+digest,flush=True)


if __name__=='__main__':main()
