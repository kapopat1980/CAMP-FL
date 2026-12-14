// Render a JSON manuscript spec into a journal-style .docx
const fs = require('fs');
const D = require('docx');
const { Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, WidthType, AlignmentType,
  HeadingLevel, BorderStyle, ShadingType, TabStopType, LevelFormat, Footer, PageNumber, LineRuleType } = D;
const spec = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));
const FONT = 'Times New Roman';
const W = 9360; // text width (1in margins, Letter)

// inline markup: **bold**, *italic*, _{sub}, ^{sup}
function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*]+\*|_\{[^}]*\}|\^\{[^}]*\})/g;
  let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const s = m[0];
    if (s.startsWith('**')) out.push(new TextRun({ text: s.slice(2, -2), bold: true, font: FONT, ...base }));
    else if (s.startsWith('*')) out.push(new TextRun({ text: s.slice(1, -1), italics: true, font: FONT, ...base }));
    else if (s.startsWith('_')) out.push(new TextRun({ text: s.slice(2, -1), subScript: true, font: FONT, ...base }));
    else out.push(new TextRun({ text: s.slice(2, -1), superScript: true, font: FONT, ...base }));
    last = m.index + s.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}
const sp = { line: 360, lineRule: LineRuleType.AUTO }; // 1.5 spacing (review format)
const children = [];
for (const b of spec) {
  if (b.t === 'title') children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240 }, children: runs(b.text, { size: 32, bold: true }) }));
  else if (b.t === 'center') children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 80 }, children: runs(b.text, { size: b.size || 22 }) }));
  else if (b.t === 'h1') children.push(new Paragraph({ heading: HeadingLevel.HEADING_1, children: runs(b.text) }));
  else if (b.t === 'h2') children.push(new Paragraph({ heading: HeadingLevel.HEADING_2, children: runs(b.text) }));
  else if (b.t === 'h3') children.push(new Paragraph({ heading: HeadingLevel.HEADING_3, children: runs(b.text) }));
  else if (b.t === 'p') children.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { ...sp, after: 120 }, children: runs(b.text, { size: 24 }) }));
  else if (b.t === 'ref') children.push(new Paragraph({ alignment: AlignmentType.LEFT, spacing: { after: 80 }, indent: { left: 567, hanging: 567 }, children: runs(b.text, { size: 21 }) }));
  else if (b.t === 'bullet') children.push(new Paragraph({ numbering: { reference: 'bul', level: 0 }, alignment: AlignmentType.JUSTIFIED, spacing: { ...sp, after: 60 }, children: runs(b.text, { size: 24 }) }));
  else if (b.t === 'eq') children.push(new Paragraph({ tabStops: [{ type: TabStopType.CENTER, position: W / 2 }, { type: TabStopType.RIGHT, position: W }],
      spacing: { before: 60, after: 120 }, children: [new TextRun({ text: '\t', font: FONT }), ...runs(b.text, { size: 24, font: 'Cambria Math' }), new TextRun({ text: `\t(${b.n})`, font: FONT, size: 24 })] }));
  else if (b.t === 'code') { for (const line of b.lines) children.push(new Paragraph({ spacing: { after: 0, line: 260 }, shading: { type: ShadingType.CLEAR, fill: 'F4F6F6' }, children: runs(line, { size: 19, font: 'Consolas' }) })); children.push(new Paragraph({ spacing: { after: 120 }, children: [] })); }
  else if (b.t === 'cap') children.push(new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 60, after: 200 }, keepNext: !!b.keepNext, children: runs(b.text, { size: 20 }) }));
  else if (b.t === 'img') {
    const buf = fs.readFileSync(b.path); const w = b.w || 600; const h = Math.round(w * b.ratio);
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120 }, children: [new ImageRun({ type: 'png', data: buf, transformation: { width: w, height: h }, altText: { title: b.alt || 'figure', description: b.alt || 'figure', name: 'fig' } })] }));
  }
  else if (b.t === 'table') {
    const ncol = b.rows[0].length; const widths = b.widths ? b.widths.map(x => Math.round(x * W)) : Array(ncol).fill(Math.floor(W / ncol));
    const tw = widths.reduce((a, c) => a + c, 0);
    const border = { style: BorderStyle.SINGLE, size: 4, color: '808080' };
    const rows = b.rows.map((r, i) => new TableRow({ tableHeader: i === 0, cantSplit: true, children: r.map((c, j) => new TableCell({
      width: { size: widths[j], type: WidthType.DXA }, margins: { top: 40, bottom: 40, left: 70, right: 70 },
      borders: { top: border, bottom: border, left: border, right: border },
      shading: i === 0 ? { type: ShadingType.CLEAR, fill: 'DCE6E6' } : undefined,
      children: [new Paragraph({ alignment: j === 0 ? AlignmentType.LEFT : AlignmentType.CENTER, children: runs(String(c), { size: b.fs || 18, bold: i === 0 }) })] })) }));
    children.push(new Table({ width: { size: tw, type: WidthType.DXA }, columnWidths: widths, rows }));
    if (b.note) children.push(new Paragraph({ spacing: { before: 40, after: 200 }, children: runs(b.note, { size: 17, italics: false }) }));
    else children.push(new Paragraph({ spacing: { after: 160 }, children: [] }));
  }
  else if (b.t === 'pagebreak') children.push(new Paragraph({ pageBreakBefore: true, children: [] }));
}
const doc = new Document({
  creator: 'Authors', title: spec[0].text,
  styles: {
    default: { document: { run: { font: FONT, size: 24 } } },
    paragraphStyles: [
      { id: 'Heading1', name: 'Heading 1', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 28, bold: true }, paragraph: { spacing: { before: 300, after: 120 }, keepNext: true, outlineLevel: 0 } },
      { id: 'Heading2', name: 'Heading 2', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 25, bold: true }, paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
      { id: 'Heading3', name: 'Heading 3', basedOn: 'Normal', next: 'Normal', quickFormat: true, run: { font: FONT, size: 24, bold: true, italics: true }, paragraph: { spacing: { before: 160, after: 80 }, keepNext: true, outlineLevel: 2 } },
    ] },
  numbering: { config: [{ reference: 'bul', levels: [{ level: 0, format: LevelFormat.BULLET, text: '•', alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 567, hanging: 283 } } } }] }] },
  sections: [{ properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children }],
});
Packer.toBuffer(doc).then(b => { fs.writeFileSync(process.argv[3], b); console.log('written', process.argv[3]); });
