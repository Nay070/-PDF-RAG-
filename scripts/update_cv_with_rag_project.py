from copy import deepcopy
from pathlib import Path

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph


SOURCE_PATH = Path(r"C:\Users\zenny\Desktop\cv.docx")
OUTPUT_PATH = Path(r"C:\Users\zenny\Documents\Codex\2026-07-18\ni-s\cv_rag_project.docx")


def copy_run_format(source_run, target_run):
    """复制参考文本的字符格式，保持原简历的字体、字号与颜色一致。"""
    if source_run._r.rPr is None:
        return
    target_rpr = target_run._r.get_or_add_rPr()
    target_run._r.remove(target_rpr)
    target_run._r.insert(0, deepcopy(source_run._r.rPr))


def insert_paragraph_before(anchor, source, segments):
    """在锚点段落前插入一段，并复用参考段落的格式。"""
    paragraph_xml = anchor._p.makeelement(qn("w:p"))
    anchor._p.addprevious(paragraph_xml)
    paragraph = Paragraph(paragraph_xml, anchor._parent)
    if source._p.pPr is not None:
        paragraph._p.insert(0, deepcopy(source._p.pPr))

    for text, reference_run in segments:
        run = paragraph.add_run(text)
        copy_run_format(reference_run, run)
    return paragraph


def main():
    """在第一段项目经历后插入本地 PDF RAG 项目，其他内容保持不变。"""
    document = Document(SOURCE_PATH)
    paragraphs = document.paragraphs

    # 使用第二个项目的标题作为插入锚点，使新项目保留在“项目经历”区域内。
    anchor = next(p for p in paragraphs if p.text.strip() == "项目名称：智慧政务助手")

    # 复用原简历中同类段落的格式，避免引入新的视觉样式。
    project_title = paragraphs[33]
    field_line = paragraphs[34]
    architecture_line = paragraphs[48]
    section_label = paragraphs[49]
    body_line = paragraphs[37]
    responsibility_line = paragraphs[39]
    result_label = paragraphs[41]
    result_line = paragraphs[42]

    insert_paragraph_before(anchor, project_title, [
        ("项目名称：本地 PDF 智能问答与 RAG 评测平台", project_title.runs[0]),
    ])
    insert_paragraph_before(anchor, field_line, [
        ("开发时间：", field_line.runs[0]),
        ("2026.07", field_line.runs[1]),
    ])
    insert_paragraph_before(anchor, architecture_line, [
        ("软件架构：", architecture_line.runs[0]),
        ("Python + Streamlit + LangChain + Chroma + DeepSeek + DashScope", architecture_line.runs[1]),
    ])
    insert_paragraph_before(anchor, section_label, [
        ("项目描述：", section_label.runs[0]),
    ])
    insert_paragraph_before(anchor, body_line, [
        ("面向专业书籍 PDF 的本地知识库问答应用，支持文档导入、解析、持久化存储、检索问答、方案对比与效果评测。", body_line.runs[0]),
    ])
    insert_paragraph_before(anchor, result_label, [
        ("责任描述：", result_label.runs[0]),
    ])
    insert_paragraph_before(anchor, responsibility_line, [
        ("设计并实现 Baseline / Advanced 双方案 RAG 链路：基线按页切分；增强方案基于 PyMuPDF 解析版面与标题路径，按语义块切分。", responsibility_line.runs[0]),
    ])
    insert_paragraph_before(anchor, responsibility_line, [
        ("集成 DashScope text-embedding-v4、Chroma 本地向量库、BM25 与 Dense 检索的 RRF 融合，并支持 Qwen 重排模型按配置开关启用。", responsibility_line.runs[0]),
    ])
    insert_paragraph_before(anchor, responsibility_line, [
        ("接入 DeepSeek Chat 生成回答；实现来源引用、检索日志、评测集管理及 Streamlit 可视化界面。", responsibility_line.runs[0]),
    ])
    insert_paragraph_before(anchor, result_label, [
        ("工作成果：", result_label.runs[0]),
    ])
    insert_paragraph_before(anchor, result_line, [
        ("在 12 条评测集上，增强方案 MRR@5 达 0.9167、Recall@1 达 0.9167，较基线分别提升 0.0556、0.1667。", result_line.runs[0]),
    ])

    document.save(OUTPUT_PATH)
    print(OUTPUT_PATH)


if __name__ == "__main__":
    main()
