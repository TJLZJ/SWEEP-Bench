"""Canonical physical targets shared by execution and RTC committed prefixes."""
import numpy as np

LOW=np.array([-2.8973,-1.7628,-2.8973,-3.0718,-2.8973,-.0175,-2.8973,0.],dtype=np.float32)
HIGH=np.array([2.8973,1.7628,2.8973,-.0698,2.8973,3.7525,2.8973,1.],dtype=np.float32)


def physical_targets(value):
    value=np.asarray(value,dtype=np.float32)
    if value.shape[-1]!=8 or not np.isfinite(value).all():raise ValueError('Invalid action targets')
    return np.clip(value,LOW,HIGH)


def controller_targets(value):
    result=physical_targets(value).copy();result[...,7]=2*result[...,7]-1
    return result
