"""Original SVG linework for the interface. It contains no specimen data."""
from math import sin, cos, pi
from base64 import b64encode
from functools import lru_cache

SYMBOLS = {
    'overview':'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
    'lab':'M8 3H4a1 1 0 0 0-1 1v4M16 3h4a1 1 0 0 1 1 1v4M3 16v4a1 1 0 0 0 1 1h4M21 16v4a1 1 0 0 1-1 1h-4M2 12h20M8 9a4 4 0 0 1 8 0M9 15v1m6-1v1',
    'model':'M3 3v18h18M8 16v-5m5 5V5m5 11V8',
    'book':'M4 5q0-2 2-2h13v18H6q-2 0-2-2zM4 19q0-2 2-2h13M8 3v14m3-9h5',
    'layers':'M2 7l10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5',
    'pulse':'M1 12h6l3-8 4 16 3-8h6',
    'target':'M21 12a9 9 0 1 1-9-9m5 9a5 5 0 1 1-5-5m0 5 9-9m-4 0v4h4',
    'data':'M3 6c0-5 18-5 18 0S3 11 3 6v12c0 5 18 5 18 0V6M3 12c0 5 18 5 18 0',
    'arrow':'M4 12h16m-6-6 6 6-6 6'
}

def icon(name):
    return f'<svg aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.65" stroke-linejoin="round" stroke-linecap="round"><path d="{SYMBOLS[name]}"/></svg>'

def uri(svg):
    return 'data:image/svg+xml;base64,' + b64encode(svg.encode()).decode()

def print_lines():
    lines = []
    for i in range(16):
        r = 4 + 4.6*i
        end = 2.5 + .65*cos(i*.7)
        start = -2.6 + .45*sin(i*.9)
        d = f'M {-r*.18} {r*.75} C {-r*1.1} {r*.3} {r*.9} {-r*.75} 0 {-r}' if i==0 else ''
        for j in range(101):
            a = start+(end-start)*j/100
            x = r*sin(a)*.86 + 4*sin(a*2) + .12*r*cos(a)
            y = -r*cos(a) + (r*.55 if cos(a)<0 else 0)*cos(a)**2
            x += 6*sin(y/23)
            d += ('M' if j in (0, 35 if i in [3,7,12] else -1) else 'L')+f'{x:.1f},{y:.1f}'
        lines.append(f'<path d="{d}"/>')
    return ''.join(lines)

@lru_cache
def brand():
    mark = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-76 -86 152 203" fill="none" stroke="#61e9bb" stroke-width="6" stroke-linecap="round">{print_lines().replace("stroke-width","width")}</svg>'
    # Use fewer ridges at wordmark size.
    mark = mark.split('<path')[0]+''.join('<path'+s for s in mark.split('<path')[2::2]).split('</svg>')[0]+'</svg>'
    return uri(mark)

@lru_cache
def banknote():
    waves = ''.join(f'<path d="M0 {y} C110 {y-115} 167 {340-y} 302 {y} S540 {y-113} 676 {y+30}"/>' for y in range(-55,410,5))
    rose = ''.join(f'<ellipse rx="130" ry="92" transform="rotate({a})"/>' for a in range(0,180,4))
    small = ''.join(f'<ellipse rx="61" ry="30" transform="rotate({a})"/>' for a in range(0,180,6))
    ticks = ''.join(f'<path d="M0 -143v{8 if a%30==0 else 3}" transform="rotate({a})"/>' for a in range(0,360,3))
    lines = ''.join(f'<rect x="{i}" y="{i}" width="{640-2*i}" height="{320-2*i}" rx="3"/>' for i in [3,9,12,21,24,26])
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 770 480">
    <defs>
    <linearGradient id="paper" x2="1" y2=".35"><stop stop-color="#09252a"/><stop offset=".55" stop-color="#115044"/><stop offset="1" stop-color="#08252a"/></linearGradient>
    <pattern id="braid" width="15" height="16" patternUnits="userSpaceOnUse"><path d="M0 8Q7 -6 15 8T30 8M0 8Q7 22 15 8" fill="none" stroke="#8aecbe" stroke-width=".8"/></pattern>
    <clipPath id="edge"><rect x="13" y="13" width="614" height="294"/></clipPath>
    <g id="coin" stroke="#9bf1ba" fill="none" stroke-width=".7">{small}<circle r="35" fill="#102e2f" stroke="#e6c685" stroke-width="1.5"/><circle r="32"/></g>
    </defs>
    <g transform="translate(385 240) rotate(-11) skewX(5) translate(-320 -160)">
    <rect width="640" height="320" rx="6" fill="url(#paper)" stroke="#91f7c9" stroke-width="2"/>
    <g fill="none" stroke="#7ae5b3" stroke-width=".75">{lines}</g>
    <g clip-path="url(#edge)" stroke="#7bedb6" fill="none" stroke-width=".7" opacity=".65">{waves}</g>
    <path d="M15 14h610v12H15zM15 294h610v12H15z" fill="url(#braid)"/>
    <path d="M527 14h24v292h-24z" fill="#b9a362" opacity=".31"/>
    <path d="M531 14v292m16 0V14" stroke="#f9d288" stroke-width="2" stroke-dasharray="10 4"/>
    <g fill="#faf1c8" font-family="Georgia,serif" text-anchor="middle">
    <use href="#coin" x="90" y="87"/><use href="#coin" x="554" y="231"/>
    <text x="90" y="98" font-size="32">01</text><text x="554" y="242" font-size="32">01</text>
    <text x="118" y="207" font-size="31" letter-spacing="4">CASH</text><text x="118" y="244" font-size="39" letter-spacing="7">DNA</text>
    <text x="116" y="270" font-family="monospace" font-size="11" letter-spacing="3">SPECIMEN</text>
    <text x="538" y="113" font-family="monospace" font-size="15" letter-spacing="3">CD • 0267</text>
    <path stroke="#f3d292" d="M479 128h121m-121 4h121"/>
    </g>
    <g transform="translate(320 160)" stroke="#8defc1" fill="none" stroke-width=".9">
    <circle r="141" fill="#0b302f"/>{rose}<g stroke="#e9ce8b" stroke-width="2">{ticks}</g>
    <circle r="134"/><circle r="106" fill="#08282a" stroke-width="2"/><circle r="101" stroke="#ecc87e"/>
    <g transform="translate(0 -8) rotate(16) scale(1.05)" stroke="#a2ffd3" stroke-linecap="round" stroke-width="2.5">{print_lines()}</g>
    </g></g></svg>"""
    return uri(svg)

