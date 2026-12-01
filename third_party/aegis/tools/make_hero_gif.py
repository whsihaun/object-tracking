"""Hero montage GIF for the AEGIS README: the four live demos at a glance,
rendered in the site's dark house style (mirrors docs/site landing teasers)."""
import math
from PIL import Image, ImageDraw, ImageFont

S = 2                      # supersample for antialiasing
W, H = 760, 600
N = 48                     # frames (seamless loop, T = i/N)
TAU = math.tau

BG=(10,10,15); PANEL=(19,19,28); LINE=(35,35,47); INK=(231,231,239); MUTED=(138,138,156)
C1=(124,196,255); C2=(255,180,84); C3=(126,231,135); C4=(180,140,255)

ARIAL_B="/System/Library/Fonts/Supplemental/Arial Bold.ttf"
MONO="/System/Library/Fonts/SFNSMono.ttf"
def F(p,s): return ImageFont.truetype(p, s*S)
f_badge=F(MONO,12); f_chip=F(MONO,11); f_tag=F(MONO,12)

def grad_row(width, stops):
    import numpy as np
    xs=np.linspace(0,1,width); row=np.zeros((width,3),np.float32)
    for i in range(len(stops)-1):
        p0,c0=stops[i]; p1,c1=stops[i+1]; m=(xs>=p0)&(xs<=p1)
        u=(xs[m]-p0)/(p1-p0); row[m]=np.array(c0)*(1-u[:,None])+np.array(c1)*u[:,None]
    return row

def draw_grad_text(img, xy, text, font, stops):
    import numpy as np
    d=ImageDraw.Draw(img); w=int(d.textlength(text,font=font)); h=font.size+6*S
    mask=Image.new("L",(w,h),0); ImageDraw.Draw(mask).text((0,0),text,font=font,fill=255)
    strip=Image.fromarray(np.tile(grad_row(w,stops)[None,:,:],(h,1,1)).astype("uint8"),"RGB")
    img.paste(strip, (xy[0],xy[1]), mask)

def chip(d, x, y, label, col):
    w=int(d.textlength(label,font=f_chip)); pad=6*S; h=18*S
    d.rounded_rectangle([x,y,x+w+2*pad,y+h], radius=5*S, fill=(8,8,12), outline=LINE, width=S)
    d.text((x+pad, y+3*S), label, font=f_chip, fill=col)

def scene_control(d, r, T):
    x0,y0,x1,y1=r; w=x1-x0; h=y1-y0; mx=(x0+x1)/2; my=(y0+y1)/2
    tx=mx+0.30*w*math.sin(TAU*T); ty=my+0.15*h*math.sin(TAU*T+1.0)
    rx=mx+0.30*w*math.sin(TAU*T-0.8); ry=my+0.15*h*math.sin(TAU*T+1.0-0.8)
    R=6*S
    d.ellipse([tx-11*S,ty-11*S,tx+11*S,ty+11*S], outline=(80,80,96), width=S)
    d.ellipse([tx-R,ty-R,tx+R,ty+R], fill=(240,240,246))
    cr=15*S
    d.ellipse([rx-cr,ry-cr,rx+cr,ry+cr], outline=C1, width=2*S)
    for dx,dy in [(-1,0),(1,0),(0,-1),(0,1)]:
        d.line([rx+dx*6*S,ry+dy*6*S,rx+dx*22*S,ry+dy*22*S], fill=C1, width=2*S)

def scene_fire(d, r, T):
    x0,y0,x1,y1=r; w=x1-x0; h=y1-y0
    gx=x0+0.10*w; gy=y1-0.16*h
    ttx=x0+0.52*w+0.30*w*T; tty=y0+0.34*h+6*S*math.sin(TAU*T)
    lead=ttx+0.06*w; arcH=0.44*h
    def xat(s): return gx+(lead-gx)*s
    def yat(s): return (1-s)*gy+s*tty-arcH*4*s*(1-s)
    pts=[(xat(s/40),yat(s/40)) for s in range(41)]
    d.line(pts, fill=(120,90,50), width=2*S, joint="curve")
    d.ellipse([ttx-6*S,tty-6*S,ttx+6*S,tty+6*S], fill=C2)
    dx,dy=xat(T),yat(T)
    d.ellipse([dx-4*S,dy-4*S,dx+4*S,dy+4*S], fill=(255,217,168))
    d.rectangle([gx-7*S,gy-4*S,gx+7*S,gy+5*S], fill=MUTED)

def scene_vision(d, r, T):
    x0,y0,x1,y1=r; w=x1-x0; h=y1-y0; n=11
    gw=w/n; gh=(h-16*S)/n; cxp=n*0.5; cyp=n*0.46; R=3.0
    for j in range(n):
        for i in range(n):
            dd=math.hypot(i-cxp,j-cyp); blob=max(0,1-dd/R)
            sh=0.18+0.14*math.sin(TAU*T+i*0.7+j*0.9); v=min(1,blob*0.95+sh)
            col=(int(40+blob*40), int(60+v*150), int(70+v*80))
            gx=x0+i*gw; gy=y0+j*gh
            d.rectangle([gx+S,gy+S,gx+gw-S,gy+gh-S], fill=col)
    # "TARGET" pulse
    a=0.5+0.5*math.sin(TAU*T)
    txt="TARGET  ✓"
    col=(int(C3[0]*a+30), int(C3[1]*a+30), int(C3[2]*a+30))
    d.text((x0+2*S, y1-15*S), txt, font=f_tag, fill=col)

def scene_algo(d, r, T):
    x0,y0,x1,y1=r; w=x1-x0; h=y1-y0; my=(y0+y1)/2
    def truth(px): return my+0.24*h*math.sin((px-x0)/w*TAU*1.3+TAU*T)
    grey=[(x0+i,truth(x0+i)) for i in range(0,int(w)+1,6*S)]
    d.line(grey, fill=(110,110,126), width=2*S, joint="curve")
    est=[(x0+i,truth(x0+i)+2*S*math.sin(i*0.05)) for i in range(0,int(w)+1,6*S)]
    d.line(est, fill=C4, width=3*S, joint="curve")
    for k in range(19):
        px=x0+k/18*w; py=truth(px)+10*S*math.sin(TAU*T*1.0+k*2.3)
        d.ellipse([px-2.2*S,py-2.2*S,px+2.2*S,py+2.2*S], fill=(248,81,73))

def frame(T):
    img=Image.new("RGB",(W*S,H*S),BG)
    d=ImageDraw.Draw(img)
    # soft top glow
    import numpy as np
    yy,xx=np.mgrid[0:H*S,0:W*S].astype(np.float32); cx,cy=W*S*0.5,-H*S*0.15
    t=np.clip(np.sqrt((xx-cx)**2+(yy-cy)**2)/(W*S*0.6),0,1)[...,None]
    glow=(np.array((22,22,29))*(1-t)+np.array(BG)*t).astype("uint8")
    img=Image.fromarray(glow,"RGB"); d=ImageDraw.Draw(img)
    # header
    M=28*S
    d.text((M, 24*S), " ".join("AEGIS"), font=f_badge, fill=MUTED)
    draw_grad_text(img, (M, 44*S), "A computer-vision turret, from first principles",
                   F(ARIAL_B,23), [(0,C1),(0.4,C2),(0.7,C3),(1,C4)])
    d.text((M, 84*S), "Four demos: the real control, fire-control, CNN & algorithm code, running live.",
           font=f_chip, fill=MUTED)
    # 2x2 grid
    top=118*S; gap=16*S
    cw=(W*S-2*M-gap)//2; ch=(H*S-top-M-gap)//2
    cells=[("CONTROL & SAFETY",C1,scene_control),("FIRE-CONTROL",C2,scene_fire),
           ("VISION · CNN",C3,scene_vision),("ALGORITHMS",C4,scene_algo)]
    for idx,(label,col,fn) in enumerate(cells):
        r=idx%2; c=idx//2  # fill column-major? we want row-major
        cxi=idx%2; cyi=idx//2
        x0=M+cxi*(cw+gap); y0=top+cyi*(ch+gap); x1=x0+cw; y1=y0+ch
        d.rounded_rectangle([x0,y0,x1,y1], radius=14*S, fill=PANEL, outline=LINE, width=S)
        pad=14*S; inner=(x0+pad, y0+pad+18*S, x1-pad, y1-pad)
        fn(d, inner, T)
        chip(d, x0+12*S, y0+12*S, label, col)
    return img.resize((W,H), Image.LANCZOS)

frames=[frame(i/N) for i in range(N)]
out="docs/media/demo.gif"
frames[0].save(out, save_all=True, append_images=frames[1:], loop=0, duration=42,
               disposal=2, optimize=True)
import os
print("wrote", out, round(os.path.getsize(out)/1e6,2), "MB", (W,H), N, "frames")
