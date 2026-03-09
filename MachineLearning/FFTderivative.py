import numpy as np 
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
# plt.rcParams['figure.figsize']=[12,12]
# plt.rcParams.update({"fontsize":18})

n=10000
L=30
dx=L/n
x=np.arange(-L/2,L/2,dx,dtype='complex')
f=4*np.cos(x)*np.exp(-np.power(x,2)/25)

fhat=np.fft.fft(f)
k1=(2*np.pi/L)*np.arange(-n/2,n/2)
# k2=(2*np.pi/L)*np.arange(0,n)
k1=np.fft.fftshift(k1)
# k2=np.fft.fftshift(k2)
dfhat1=fhat*k1*(1j)
dfFFT1=np.fft.ifft(dfhat1).real
# print(dfFFT1[int(np.floor(13.25/0.003))])
# dfhat2=fhat*k2*(1j)
# dfFFT2=np.real(np.fft.ifft(dfhat2))

plt.gca().xaxis.set_major_locator(MultipleLocator(2))  # Major ticks every 2 units
plt.gca().xaxis.set_minor_locator(MultipleLocator(0.5))  # Minor ticks every 0.5 units
plt.gca().yaxis.set_major_locator(MultipleLocator(0.5))  # Major ticks every 0.5 units
plt.gca().yaxis.set_minor_locator(MultipleLocator(0.1)) 
plt.grid(which='major', color='black', linestyle='-', linewidth=0.8)
plt.grid(which='minor', color='gray', linestyle=':', linewidth=0.5)
# plt.subplot(2,1,1)
plt.plot(x,f,'-',color='red',label='function')
# plt.subplot(2,1,2)
plt.plot(x,dfFFT1,'-',color='blue',label='derivative')  
# plt.plot(x+1,dfFFT2.real,'--',color='black')
plt.legend()
plt.show()