import numpy as np 
import matplotlib.pyplot as plt

dx=0.001
L=100
x=np.arange(-L/2-dx,L/2+dx,dx)
# print(x.shape)
n=len(x)
kmax=100

f=np.zeros_like(x)
# f[2*n//5:3*n//5]=5
f[n//4:n//2]=5-x[n//4:n//2]
f[n//2:3*n//4]=5+x[n//2:3*n//4]
# f=5*np.cos(x)*np.exp(-np.power(x,2)/100)
plt.plot(x, f)
plt.title('Time Domain Signal')
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.show()

A={}
B={}
a= 0.5*np.dot(f,np.ones_like(x))*dx/L
for k in range(1,kmax+1):
    A[k]=np.dot(f,np.cos(3.1415*2*k*x/L))*dx*2/L
    B[k]=np.dot(f,np.sin(3.1415*2*k*x/L))*dx*2/L
print(a)

fs=a*np.ones_like(x)
for k in range(1,kmax+1):
    fs+= A[k]*np.cos(3.1415*2*k*x/L) + B[k]*np.sin(3.1415*2*k*x/L)

plt.plot(x, fs+a)
plt.title('Time Domain Signal')
plt.xlabel('Time')
plt.ylabel('Amplitude')
plt.show()
