"""Compact camera [R(9), C(3), fx,fy,cx,cy,k1,k2,p1,p2,k3].
Pose deltas are standardized. The tangent chart is a local calibration model
(I + [w]x)R, not a global unconstrained 3D rotation representation.
"""
import numpy as np
from numba import njit
from .dynamics import jit


@njit(cache=True,inline='always')
def distort(x,y,cam):
    r=x*x+y*y
    q=1.+r*(cam[16]+r*(cam[17]+r*cam[20]))
    return (x*q+2.*cam[18]*x*y+cam[19]*(r+2.*x*x),
            y*q+cam[18]*(r+2.*y*y)+2.*cam[19]*x*y)


@jit
def rays(c,u,v):
    a=(u-c[14])/c[12]
    b=(v-c[15])/c[13]
    x,y=a,b
    for _ in range(9):
        p,q=distort(x,y,c)
        x+=a-p
        y+=b-q
    return x,y


@njit(cache=True,inline='always')
def pin(c,x,y,z):
    a,b,d=x-c[9],y-c[10],z-c[11]
    Z=c[6]*a+c[7]*b+c[8]*d
    h,k=distort((c[0]*a+c[1]*b+c[2]*d)/Z,(c[3]*a+c[4]*b+c[5]*d)/Z,c)
    return c[12]*h+c[14],c[13]*k+c[15],Z


@jit
def project(c,eta,x,y,z,j):
    """Raw pixel Jacobian columns Xw, standardized w,C,f,c. Projection at updated calibration."""
    ax,ay,az=eta[0]*.00035,eta[1]*.00035,eta[2]*.00035
    x-=c[9]+.002*eta[3]
    y-=c[10]+.002*eta[4]
    z-=c[11]+.002*eta[5]
    X=c[0]*x+c[1]*y+c[2]*z
    Y=c[3]*x+c[4]*y+c[5]*z
    Z=c[6]*x+c[7]*y+c[8]*z
    d=Z+ax*Y-ay*X
    if d<=.1:return 0.,0.,False
    a=(X+ay*Z-az*Y)/d
    b=(Y+az*X-ax*Z)/d
    f=c[12]+1.2*eta[6]
    g=c[13]+1.2*eta[7]
    h,k=distort(a,b,c)
    r=a*a+b*b
    p1,p2=c[18],c[19]
    q=1.+r*(c[16]+r*(c[17]+r*c[20]))
    r2=2.*(c[16]+r*(2.*c[17]+3.*r*c[20]))
    m=a*b*r2+2.*(p1*a+p2*b)
    for l in range(2):
        u=(q+a*a*r2+2.*p1*b+6.*p2*a)*f/d if l==0 else m*g/d
        v=m*f/d if l==0 else (q+b*b*r2+6.*p1*b+2.*p2*a)*g/d
        w=-a*u-b*v
        j[l,3]=.00035*(Y*w-Z*v)
        j[l,4]=.00035*(Z*u-X*w)
        j[l,5]=.00035*(X*v-Y*u)
        u1=u+az*v-ay*w
        v1=v-az*u+ax*w
        w1=w+ay*u-ax*v
        for i in range(3):
            j[l,i]=c[i]*u1+c[3+i]*v1+c[6+i]*w1
            j[l,6+i]=-.002*j[l,i]
        j[l,9]=1.2*h if l==0 else 0.
        j[l,10]=1.2*k if l==1 else 0.
        j[l,11]=.25 if l==0 else 0.
        j[l,12]=.25 if l==1 else 0.
    return f*h+c[14]+eta[8]*.25,g*k+c[15]+eta[9]*.25,True
