"""Local portrait alpha and trimap-guided fine edge refinement.

This is an alpha predictor, not permission to erase. MODNet's existing subject
exclusion and an additional detailed silhouette remain mandatory downstream.
BiRefNet Portrait's export returns logits; RGB/ImageNet input. ViTMatte
uses RGB -1..1 and an unnormalized 0/.5/1 trimap, in native-resolution tiles.
"""
from __future__ import annotations
import hashlib
import importlib.util
from pathlib import Path
import threading
import cv2
import numpy as np
from .hair_auto import _image, _mask, _ellipse
from .hair_segment import HairSegmenter

DETAIL_FILENAME = 'hair_matte_birefnet_portrait.onnx'
DETAIL_SHA256 = '4c05930c0b6f1418d02eb1de81c46fe37638ba54f5a93adeb5c674521db10110'
VIT_FILENAME = 'hair_matte_vitmatte.onnx'
VIT_SHA256 = 'bf28d2e0be2c073286e88d60ad649d7123da2749a2d99133fd1098d5887e0225'


class DetailedHairMatting:
    def __init__(self, models_dir):
        self.model_path = Path(models_dir) / DETAIL_FILENAME
        self._session = None
        self._input = self._output = None
        self._size = None
        self._dtype = np.float32
        self._cache_key = self._cache_alpha = None
        self._lock = threading.RLock()

    @property
    def available(self):
        return self.model_path.is_file() and importlib.util.find_spec('onnxruntime') is not None

    def _load_session(self):
        if self._session is None:
            with self.model_path.open('rb') as stream:
                actual = hashlib.file_digest(stream, 'sha256').hexdigest()
            if actual != DETAIL_SHA256:
                raise RuntimeError('ไฟล์โมเดลขอบผมละเอียดไม่ครบหรือไม่ตรงรุ่น กรุณาโหลดโมเดลใหม่')
            import onnxruntime as ort
            options=ort.SessionOptions()
            options.intra_op_num_threads=2
            options.inter_op_num_threads=1
            options.enable_mem_pattern=False
            options.enable_cpu_mem_arena=False
            options.graph_optimization_level=ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            options.log_severity_level=3
            session=ort.InferenceSession(self.model_path.read_bytes(),sess_options=options,
                                         providers=['CPUExecutionProvider'])
            inputs, outputs = session.get_inputs(), session.get_outputs()
            if (len(inputs) != 1 or not outputs or inputs[0].type not in ('tensor(float)','tensor(float16)')
                    or inputs[0].shape[:2] != [1,3]
                    or inputs[0].shape[2:] != [1024,1024]):
                raise RuntimeError('Unexpected BiRefNet Portrait input contract.')
            self._input, self._output = inputs[0].name, outputs[-1].name
            self._size = (1024,1024)
            self._dtype = np.float16 if inputs[0].type=='tensor(float16)' else np.float32
            self._session = session
        return self._session

    @staticmethod
    def _preprocess(rgb, size=(1024,1024)):
        pixels = cv2.resize(rgb,size,interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
        pixels = (pixels - np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
        return np.ascontiguousarray(pixels.transpose(2,0,1)[None])

    def segment(self, rgb, face_boxes=(), *, portrait=True):
        source = _image(rgb)
        if not HairSegmenter._face_boxes(face_boxes):
            return np.zeros(source.shape[:2],np.float32)
        key=(source.shape,hashlib.blake2b(memoryview(source),digest_size=16).digest())
        with self._lock:
            if key == self._cache_key:
                return self._cache_alpha.copy()
            session = self._load_session()
            tensor = self._preprocess(source,self._size).astype(self._dtype)
            raw = np.asarray(session.run([self._output],{self._input:tensor})[0])
            if raw.shape != (1,1,1024,1024) or not np.isfinite(raw).all():
                raise RuntimeError('BiRefNet Portrait returned an invalid alpha matte.')
            alpha = 1/(1+np.exp(-np.clip(raw[0,0].astype(np.float32),-40,40)))
            alpha = cv2.resize(alpha,(source.shape[1],source.shape[0]),interpolation=cv2.INTER_LINEAR)
            self._cache_key,self._cache_alpha=key,alpha.astype(np.float32)
            return self._cache_alpha.copy()


class HairEdgeRefiner:
    TILE=512
    STRIDE=384

    def __init__(self,models_dir):
        self.model_path=Path(models_dir)/VIT_FILENAME
        self._session=None
        self._input=self._output=None
        self._cache_key=self._cache_alpha=None
        self._lock=threading.RLock()

    @property
    def available(self):
        return self.model_path.is_file() and importlib.util.find_spec('onnxruntime') is not None

    def _load_session(self):
        if self._session is None:
            with self.model_path.open('rb') as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=VIT_SHA256:
                    raise RuntimeError('ไฟล์โมเดลรายละเอียดเส้นผมไม่ครบ กรุณาโหลดโมเดลใหม่')
            from .hair_neural import _session
            session=_session(self.model_path);inputs,outputs=session.get_inputs(),session.get_outputs()
            if (len(inputs)!=1 or not outputs or len(inputs[0].shape)!=4
                    or isinstance(inputs[0].shape[1],int) and inputs[0].shape[1]!=4
                    or inputs[0].type!='tensor(float)'):
                raise RuntimeError('Unexpected ViTMatte RGB+trimap input contract.')
            self._input,self._output=inputs[0].name,outputs[0].name
            self._session=session
        return self._session

    @staticmethod
    def _preprocess(rgb,trimap):
        pixels=rgb.astype(np.float32)/127.5-1
        channels=np.concatenate((pixels,trimap[...,None]),axis=2)
        h,w=rgb.shape[:2];ph=(-h)%32;pw=(-w)%32
        channels=np.pad(channels,((0,ph),(0,pw),(0,0)))
        return np.ascontiguousarray(channels.transpose(2,0,1)[None])

    def _infer(self,rgb,trimap):
        session=self._load_session();tensor=self._preprocess(rgb,trimap)
        raw=np.asarray(session.run([self._output],{self._input:tensor})[0])
        if raw.ndim!=4 or raw.shape[:2]!=(1,1) or raw.shape[2:]!=tensor.shape[2:] or not np.isfinite(raw).all():
            raise RuntimeError('ViTMatte returned an invalid detailed alpha matte.')
        return np.clip(raw[0,0,:rgb.shape[0],:rgb.shape[1]],0,1).astype(np.float32)

    def refine(self,rgb,coarse,face_boxes=(),hair_probability=None):
        source=_image(rgb);coarse=_mask(coarse,source.shape[:2],'Portrait alpha')
        boxes=HairSegmenter._face_boxes(face_boxes)
        if not boxes:return coarse.copy()
        prob=None if hair_probability is None else _mask(hair_probability,coarse.shape,'Hair probability')
        key=(source.shape,hashlib.blake2b(memoryview(source),digest_size=16).digest(),
             hashlib.blake2b(memoryview(coarse),digest_size=16).digest(),tuple(boxes),
             None if prob is None else hashlib.blake2b(memoryview(prob),digest_size=16).digest())
        with self._lock:
            if key==self._cache_key:return self._cache_alpha.copy()
            radius=max(8,round(min(b[2] for b in boxes)*.075))
            definite=cv2.erode((coarse>.97).astype(np.uint8),_ellipse(max(3,radius*.25)))!=0
            possible=cv2.dilate((coarse>.004).astype(np.uint8),_ellipse(radius))!=0
            trimap=np.where(definite,1.,np.where(possible,.5,0.)).astype(np.float32)
            zone=np.zeros(coarse.shape,np.uint8)
            for x,y,fw,fh in boxes:
                x0,y0=max(0,int(x-fw*1.1)),max(0,int(y-fh*1.3))
                x1,y1=min(source.shape[1],int(x+fw*2.1)),min(source.shape[0],int(y+fh*3.5))
                zone[y0:y1,x0:x1]=1
            if prob is not None:
                zone &= cv2.dilate((prob>.08).astype(np.uint8),_ellipse(radius*3))
            unknown=(trimap==.5)&(zone!=0)
            total=np.zeros(coarse.shape,np.float32);weights=np.zeros_like(total)
            h,w=coarse.shape
            def starts(length):
                return sorted(set(list(range(0,max(1,length-self.TILE+1),self.STRIDE))+[max(0,length-self.TILE)]))
            for y in starts(h):
                for x in starts(w):
                    y1,x1=min(h,y+self.TILE),min(w,x+self.TILE)
                    target=unknown[y:y1,x:x1]
                    if np.count_nonzero(target)<8:continue
                    alpha=self._infer(source[y:y1,x:x1],trimap[y:y1,x:x1])
                    hh,ww=alpha.shape
                    wy=np.minimum(np.arange(hh)+1,np.arange(hh,0,-1));wx=np.minimum(np.arange(ww)+1,np.arange(ww,0,-1))
                    weight=np.minimum(wy[:,None],wx[None,:]).astype(np.float32)
                    total[y:y1,x:x1]+=alpha*weight;weights[y:y1,x:x1]+=weight
            result=coarse.copy();use=unknown&(weights>0)
            result[use]=total[use]/weights[use]
            self._cache_key,self._cache_alpha=key,result
            return result.copy()
