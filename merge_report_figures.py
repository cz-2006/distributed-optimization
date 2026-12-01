"""将报告新图的同源矢量 PDF 追加到实验结果 PDF，保留原版和来源记录。"""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results/synthetic-formal"
TEMP = ROOT / "results/tmp/merged-pdf-preview"
sys.path.insert(0, str(ROOT / "results/tmp/pdf-tools"))
import pymupdf


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    TEMP.mkdir(parents=True, exist_ok=True)
    archive = RESULTS / "archive"
    archive.mkdir(exist_ok=True)
    # 旧报告的图 5、6 已位于原 PDF 第 4、8 页，只追加其余五张新图。
    additions = [(1, "small-worker-convergence"), (2, "medium-worker-convergence"),
                 (3, None), (4, "method-relative-changes"), (7, "solve-total-dumbbell")]
    records = []
    for topic, folder in [("1f", "1f-proximal-gradient"), ("2d", "2d-linear-programming-simplex-methods")]:
        target = RESULTS / f"{topic}_results.pdf"
        original = archive / f"{topic}_results-original.pdf"
        if not original.exists():
            shutil.copy2(target, original)
        provenance_path = ROOT / folder / "figures/sources.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        assert all(item["source_pdf_sha256"] == sha(original) for item in provenance["figures"])
        inputs, mapping = {}, []
        with pymupdf.open(original) as base, pymupdf.open() as merged:
            assert len(base) == 8
            merged.insert_pdf(base)
            for number, stem in additions:
                stem = stem or ("matrix-product-work" if topic == "1f" else "pricing-pivot-tradeoff")
                pdf = ROOT / folder / "figures" / f"{stem}.pdf"
                svg = pdf.with_suffix(".svg")
                assert "<image" not in svg.read_text(encoding="utf-8")
                inputs[svg.relative_to(ROOT).as_posix()] = sha(svg)
                inputs[pdf.relative_to(ROOT).as_posix()] = sha(pdf)
                with pymupdf.open(pdf) as source:
                    assert len(source) == 1 and not source[0].get_images()
                    merged.insert_pdf(source)
                mapping.append({"report_figure": number, "page_1_based": len(merged),
                                "source_pdf": pdf.relative_to(ROOT).as_posix(),
                                "source_svg": svg.relative_to(ROOT).as_posix()})
            merged.set_metadata(dict(base.metadata, title=f"{topic}: experiment results and report figures"))
            merged.set_toc([[1, "Original experiment results", 1]] +
                           [[1, f"Report figure {item['report_figure']}", item["page_1_based"]] for item in mapping])
            temporary = TEMP / f"{topic}-merged.pdf"
            merged.save(temporary, garbage=4, deflate=True)
        # 对比每页实际渲染，确保前八页未变、新增页与源图一致。
        with pymupdf.open(temporary) as result, pymupdf.open(original) as base:
            assert len(result) == 13 and all(not page.get_images() for page in result)
            for page in range(8):
                assert result[page].get_pixmap().samples == base[page].get_pixmap().samples
            for item in mapping:
                index = item["page_1_based"] - 1
                with pymupdf.open(ROOT / item["source_pdf"]) as source:
                    assert result[index].get_pixmap().samples == source[0].get_pixmap().samples
                result[index].get_pixmap(matrix=pymupdf.Matrix(1.2, 1.2), alpha=False).save(
                    TEMP / f"{topic}-page-{index + 1}.png")
        os.replace(temporary, target)
        # 旧 SVG 仍来自原版 PDF，避免把旧哈希误指向已扩充的文件。
        for item in provenance["figures"]:
            item["source_pdf"] = f"../results/synthetic-formal/archive/{original.name}"
        provenance_path.write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        assert all(sha(ROOT / path) == checksum for path, checksum in inputs.items())
        records.append({"topic": topic, "target": target.relative_to(ROOT).as_posix(),
                        "target_sha256": sha(target), "original": original.relative_to(ROOT).as_posix(),
                        "original_sha256": sha(original), "pages": 13,
                        "original_pages_render_identical": True, "added_pages_render_identical": True,
                        "embedded_raster_images": 0, "inputs_sha256": inputs, "added_pages": mapping,
                        "existing_report_figures": {"5": 4, "6": 8}})
        print(f"{topic}: 13 vector pages; original 8 and added 5 verified pixel-identical to sources.")
    (ROOT / "experiments/pdf_figure_merge.json").write_text(
        json.dumps({"operation": "Append report figures without rerunning experiments", "outputs": records},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
