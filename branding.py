"""Academic presentation and submission covers. Never run the scientific notebook here."""
from pathlib import Path
from functools import lru_cache
from html import escape
import base64
import json

ROOT = Path(__file__).resolve().parent
VISUALS = ROOT / 'assets' / 'visuals'
TEAM = json.loads((ROOT/'assets/team/team.json').read_text(encoding='utf8'))
LINKS = {
    'GitHub':'https://github.com/kenzyyy132/CASH-DNA',
    'Google Colab':'https://colab.research.google.com/github/kenzyyy132/CASH-DNA/blob/main/notebooks/CASH_DNA_Beginner.ipynb',
    'UCI dataset':'https://doi.org/10.24432/C55P57'
}


@lru_cache
def visual(name):
    raw = (VISUALS / (name + '.svg')).read_bytes()
    return 'data:image/svg+xml;base64,' + base64.b64encode(raw).decode()


def student_label(person):
    if TEAM['show_student_ids']:
        return f"{person['name']} · Student ID {person['student_id'] or 'Pending'}"
    return person['name']


def links():
    return ''.join(f'<a href="{url}" target="_blank" rel="noopener noreferrer">{name} ↗</a>'
                   for name,url in LINKS.items())


def masthead():
    return f"""<details class="indexdrawer"><summary aria-label="Project resources">
        <div class="word"><img src="{visual('fingerprint')}" alt="">CASH<span>DNA</span><b>⌄</b></div>
        </summary><aside><small>PROJECT RESOURCES</small>
        <img alt="" src="{visual('bundles')}"><strong>{escape(TEAM['title'])}</strong>
        <nav>{links()}</nav><p>{escape(TEAM['university'])} · {escape(TEAM['course'])}</p></aside></details>"""


def team_panel():
    cards = ''
    for number, person in enumerate(TEAM['students'],1):
        sid = f"Student ID · {person['student_id'] or 'Pending'}" if TEAM['show_student_ids'] else 'Project developer'
        cards += f"""<article class="identity">
            <div class="foilhead"><span>CASH DNA</span><span>ECU &nbsp; / &nbsp; 0{number}</span></div>
            <div class="crest">{escape(person['monogram'])}</div>
            <h3>{escape(person['name'])}</h3><div class="sid">{escape(sid)}</div>
            <span class="foilchip"></span></article>"""
    return f"""<section class="people" id="team">
        <div class="eyebrow">07 / Project team</div>
        <h2>THE MINDS BEHIND CASH DNA</h2>
        <p>Two minds. One scientific question. A shared vision of transforming data into intelligent financial insights.</p>
        <div class="identity-pair">{cards}</div>
        <div class="guidance"><div><small>ACADEMIC SUPERVISION</small><h2>UNDER THE GUIDANCE OF</h2></div>
        <div><strong>{escape(TEAM['instructor'])}</strong><span>Course Instructor</span></div>
        <div><strong>{escape(TEAM['assistant'])}</strong><span>Teaching Assistant</span></div></div>
        <div class="university"><b>{escape(TEAM['initials'])}</b>
        <strong>{escape(TEAM['university'])}</strong><span>{escape(TEAM['course'])}</span></div></section>"""


def cover():
    students = '<br>'.join(escape(student_label(s)) for s in TEAM['students'])
    return f"""<section class="academic">
        <small>{escape(TEAM['university'])} &nbsp; / &nbsp; {escape(TEAM['course'])}</small>
        <h1>{escape(TEAM['project'])}</h1><strong>{escape(TEAM['title'])}</strong>
        <div class="byline"><div><small>Prepared by</small>{students}</div>
        <div><small>Supervised by</small>{escape(TEAM['instructor'])}<br>{escape(TEAM['assistant'])}</div></div></section>"""


def footer():
    authors = ' &amp; '.join(escape(s['name']) for s in TEAM['students'])
    return f"""<footer class="academicfoot">
        <div><strong>{escape(TEAM['project'])} — Where Data Meets Financial Intelligence.</strong>
        <p>Developed by {authors}.<br>Under the supervision of {escape(TEAM['instructor'])} &amp; {escape(TEAM['assistant'])}.</p>
        <small>{escape(TEAM['university'])} | {escape(TEAM['course'])}</small></div>
        <nav>{links()}</nav></footer>"""


def sync_covers():
    """Run after editing the team configuration. Only Markdown changes."""
    students = '<br>\n'.join(student_label(s) for s in TEAM['students'])
    credits = (f"**{TEAM['university']} ({TEAM['initials']}) · {TEAM['course']}**\n\n"
               f"**Prepared by**<br>\n{students}\n\n"
               f"**Supervised by**<br>\n{TEAM['instructor']} — Course Instructor<br>\n"
               f"{TEAM['assistant']} — Teaching Assistant")
    start, end = '<!-- academic-cover -->', '<!-- /academic-cover -->'
    for filename in ('README.md','docs/FINAL_REPORT.md','docs/REQUIREMENTS_CHECKLIST.md','docs/SUBMISSION.md'):
        path = ROOT/filename
        text = path.read_text(encoding='utf8')
        header,rest = text.split('\n',1)
        if start in rest:
            rest = rest.split(end,1)[1]
        if filename == 'README.md':
            rest = rest.removeprefix('### '+TEAM['title']+'\n')
        block = f"{start}\n### {TEAM['title']}\n\n{credits}\n{end}"
        path.write_text(header+'\n\n'+block+'\n\n'+rest.lstrip(),encoding='utf8',newline='\n')

    path = ROOT/'notebooks/CASH_DNA.ipynb'
    book = json.loads(path.read_text(encoding='utf8'))
    cell = book['cells'][0]
    assert cell['cell_type']=='markdown'
    body = ''.join(cell['source'])
    _, separator, rest = body.partition('## 1. ')
    assert separator
    cell['source'] = (f"# {TEAM['project']} — {TEAM['title']}\n\n{credits}\n\n"
                      +separator+rest).splitlines(keepends=True)
    path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n',encoding='utf8',newline='\n')


if __name__ == '__main__':
    sync_covers()
