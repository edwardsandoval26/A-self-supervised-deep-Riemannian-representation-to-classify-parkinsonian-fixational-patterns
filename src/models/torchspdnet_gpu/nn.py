import torch as th
import torch.nn as nn
from torch.autograd import Function as F
from . import functional

dtype=th.double
device = th.device("cuda")

class BiMap(nn.Module):
    """
    Input X: (batch_size,hi) SPD matrices of size (ni,ni)
    Output P: (batch_size,ho) of bilinearly mapped matrices of size (no,no)
    Stiefel parameter of size (ho,hi,ni,no)
    """
    def __init__(self,ho,hi,ni,no):
        super(BiMap, self).__init__()
        self._W=functional.StiefelParameter(th.empty(ho,hi,ni,no,dtype=dtype,device=device))
        self._ho=ho; self._hi=hi; self._ni=ni; self._no=no
        functional.init_bimap_parameter(self._W)
    def forward(self,X):
        return functional.bimap_channels(X,self._W)

class LogEig(nn.Module):
    """
    Input P: (batch_size,h) SPD matrices of size (n,n)
    Output X: (batch_size,h) of log eigenvalues matrices of size (n,n)
    """
    def forward(self,P):
        return functional.LogEig.apply(P)

class SqmEig(nn.Module):
    """
    Input P: (batch_size,h) SPD matrices of size (n,n)
    Output X: (batch_size,h) of sqrt eigenvalues matrices of size (n,n)
    """
    def forward(self,P):
        return functional.SqmEig.apply(P)

class ReEig(nn.Module):
    """
    Input P: (batch_size,h) SPD matrices of size (n,n)
    Output X: (batch_size,h) of rectified eigenvalues matrices of size (n,n)
    """
    def forward(self,P):
        return functional.ReEig.apply(P)

class BaryGeom(nn.Module):
    '''
    Function which computes the Riemannian barycenter for a batch of data using the Karcher flow
    Input x is a batch of SPD matrices (batch_size,1,n,n) to average
    Output is (n,n) Riemannian mean
    '''
    def forward(self,x):
        return functional.BaryGeom(x)

class BatchNormSPD(nn.Module):
    """
    Input X: (N,h) SPD matrices of size (n,n) with h channels and batch size N
    Output P: (N,h) batch-normalized matrices
    SPD parameter of size (n,n)
    """
    def __init__(self,n):
        super(__class__,self).__init__()
        self.momentum=0.1
        self.running_mean=th.eye(n,dtype=dtype) ################################
        # self.running_mean=nn.Parameter(th.eye(n,dtype=dtype),requires_grad=False)
        self.weight=functional.SPDParameter(th.eye(n,dtype=dtype))
    def forward(self,X):
        N,h,n,n=X.shape
        X_batched=X.permute(2,3,0,1).contiguous().view(n,n,N*h,1).permute(2,3,0,1).contiguous()
        if(self.training):
            mean=functional.BaryGeom(X_batched)
            with th.no_grad():
                self.running_mean.data=functional.geodesic(self.running_mean,mean,self.momentum)
            X_centered=functional.CongrG(X_batched,mean,'neg')
        else:
            X_centered=functional.CongrG(X_batched,self.running_mean,'neg')
        X_normalized=functional.CongrG(X_centered,self.weight,'pos')
        return X_normalized.permute(2,3,0,1).contiguous().view(n,n,N,h).permute(2,3,0,1).contiguous()

class CovPool(nn.Module):
    """
    Input f: Temporal n-dimensionnal feature map of length T (T=1 for a unitary signal) (batch_size,n,T)
    Output X: Covariance matrix of size (batch_size,1,n,n)
    """
    def __init__(self,reg_mode='mle'):
        super(__class__,self).__init__()
        self._reg_mode=reg_mode
    def forward(self,f):
        return functional.cov_pool(f,self._reg_mode)

class CovPoolBlock(nn.Module):
    """
    Input f: L blocks of temporal n-dimensionnal feature map of length T (T=1 for a unitary signal) (batch_size,L,n,T)
    Output X: L covariance matrices, shape (batch_size,L,1,n,n)
    """
    def __init__(self,reg_mode='mle'):
        super(__class__,self).__init__()
        self._reg_mode=reg_mode
    def forward(self,f):
        ff=[functional.cov_pool(f[:,i,:,:],self._reg_mode)[:,None,:,:,:] for i in range(f.shape[1])]
        return th.cat(ff,1)

class CovPoolMean(nn.Module):
    """
    Input f: Temporal n-dimensionnal feature map of length T (T=1 for a unitary signal) (batch_size,n,T)
    Output X: Covariance matrix of size (batch_size,1,n,n)
    """
    def __init__(self,reg_mode='mle'):
        super(__class__,self).__init__()
        self._reg_mode=reg_mode
    def forward(self,f):
        return functional.cov_pool_mu(f,self._reg_mode)
    

class Gramm_Pool(nn.Module):

    """
    Input: (batch_size, c, h, w) c feature maps of size (h,w) per image in batch
    Output: (batch_size, c, c) Gramm matrix per image in batch and (batch_size, c, h*w) flattened feature maps
    """
    def __init__(self):
        super(__class__, self).__init__()
        
    def forward(self, x):
        b,c,h,w = x.size()
        x = x.view(b,c,h*w)
        gramm = th.bmm(x,x.transpose(1,2))
        return gramm.div_(h*w)




class SPD_Conv(nn.Module):

    """
    Inputs: 
        SPD1: (batch_size, 1, c,c) 
        SPD2: (batch_size, 1. c,c)
        x: (batch_size, c, h, w) c feature maps of size (h,w) per image in batch
    Output:
    """
    def __init__(self):
        super(__class__, self).__init__()
        
    def forward(self, SPD1, SPD2, x):
        b,c,h,w = x.size()
        x = x.view(b,c,h*w)
        #Finds the inverse of SPD2
        SPD2_inv = invSPD(SPD2)
        error_term = th.matmul(SPD1,SPD2_inv)
        #print(error_term.size())
        error_term = error_term.squeeze(1)
        x = th.bmm(error_term,x)
        x = x.view(b,c,h,w)
        return x.div_(h*w)
    
#Implementing invSPD function
#Finds the inverse SPD matrices in the batch of size (batch_size, 1. c,c)
def invSPD(SPD):
    b,c,h,w = SPD.size()
    SPD_inv = th.zeros_like(SPD)
    for i in range(b):
        SPD_inv[i] = th.inverse(SPD[i])
    return SPD_inv






