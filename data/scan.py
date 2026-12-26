"""measure every frame against the last, and lay out one frame every 2 s"""
import subprocess,sys,cv2,numpy as np,imageio_ffmpeg
F=imageio_ffmpeg.get_ffmpeg_exe(); w,h=320,180; p=subprocess.Popen([F,'-v','error','-i',sys.argv[1],'-vf',f'scale={w}:{h}:flags=area','-fps_mode','passthrough','-f','rawvideo','-pix_fmt','rgb24','-'],stdout=subprocess.PIPE)
q=qq=None; D=[0]; S=[0,0]; M=[]; B=[0]
while True:
    b=p.stdout.read(w*h*3)
    if len(b)<w*h*3: break
    a=np.frombuffer(b,np.uint8).reshape(h,w,3).astype(np.int16); M.append(a.mean())
    if q is not None: d=np.abs(a-q); D.append(d.mean()); B.append(d.reshape(9,20,16,20,3).mean((1,3,4)).max())
    if qq is not None: S.append(np.abs(a-qq).mean())
    qq,q=q,a
np.savez(sys.argv[2],D=D,S=S,M=M,B=B); print(len(M))
v=cv2.VideoCapture(sys.argv[1]); A=[]; k=0; n=len(M)
for f in range(30,n,120):
    v.set(1,f); im=cv2.resize(v.read()[1],(512,288),interpolation=cv2.INTER_AREA); cv2.putText(im,f"{f/60:.1f}",(430,275),0,.6,(0,255,255),2); A.append(im)
    if len(A)==40 or f+120>=n:
        A+=[A[0]*0]*(-len(A)%5); cv2.imwrite(f"check/s{k:02d}.jpg",np.vstack([np.hstack(A[i:i+5]) for i in range(0,len(A),5)]),[1,88]); A=[]; k+=1
