import json
import os
import signal
import threading
import time
import tempfile
from pathlib import Path
from collections import Counter

import cv2
import numpy as np
from math import hypot, sqrt, atan2, cos, sin, ceil
from common import (MASTER, DEMO, RENEW, ANALYSIS_VERSION, log, request, connect, QUEUE, storage_call, get, put, results, RESULTS)

cv2.setNumThreads(1)

def load_rgb(image_path):
    return to_rgb(cv2.imread(str(image_path),cv2.IMREAD_UNCHANGED))

def to_rgb(image):
    if image is None:
        raise ValueError("Не удалось открыть изображение")
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

def adjust_image(image, brightness=50, contrast=50, noise=0, sharpness=0, highlights=50, shadows=50, gamma=50):
    result = image.astype(np.float32)
    alpha = contrast / 50
    beta = (brightness - 50) * 2.55
    result = (result - 127.5) * alpha + 127.5 + beta
    result = np.clip(result, 0, 255)
    if gamma != 50:
        gamma_value = 2 ** ((50 - gamma) / 50)
        result = 255 * (result / 255) ** gamma_value
    intensity = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY) / 255
    correction = (highlights - 50) * 2.55 * intensity ** 2 + (shadows - 50) * 2.55 * (1 - intensity) ** 2
    result = np.clip(result + correction[:, :, None], 0, 255)
    if noise > 0:
        k = max(3, 2 * (noise // 10) + 1)
        result = cv2.GaussianBlur(result, (k, k), 0)
    if sharpness > 0:
        blurred = cv2.GaussianBlur(result, (5, 5), 0)
        result += sharpness / 50 * (result - blurred)
    return np.clip(result, 0, 255).astype(np.uint8)

ADJUSTMENTS = "brightness","contrast","noise","sharpness","highlights","shadows","gamma"
COLORS = {"Комета":"#ffff00","Галактика":"#0000ff","Планета":"#00ff00",
          "Звёздное поле":"#ff0000","Туманность":"#c850ff","Звезда":"#00ffff"}

def decode(data):
    return to_rgb(cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_UNCHANGED))

def preview(rgb,params):
    img = adjust_image(rgb,**{k:params[k] for k in ADJUSTMENTS if k in params})
    scale = params.get("scale",100)/100
    if scale!=1:
        h,w=img.shape[:2]
        new=max(1,round(w*scale)),max(1,round(h*scale))
        if new[0]*new[1]>20_000_000:
            raise ValueError("После масштабирования изображение слишком большое")
        img=cv2.resize(img,new,interpolation=cv2.INTER_AREA if scale<1 else cv2.INTER_CUBIC)
    return img

def png(rgb):
    ok,encoded=cv2.imencode(".png",cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("PNG encoding failed")
    return encoded.tobytes()

def draw_objects(rgb,objects):
    for obj in objects:
        radius=obj["radius"]
        if obj["type"]=="Звезда" and radius<1.5:
            continue
        center=(int(round(obj["x"])),int(round(obj["y"])))
        color=tuple(bytes.fromhex(COLORS[obj["type"]][1:]))
        cv2.circle(rgb,center,max(1,int(round(radius))),color,1,cv2.LINE_AA)

def mask_png(mask):
    return cv2.imencode(".png",mask)[1].tobytes()

def grid(width,height,rows,cols,overlap=30):
    if rows>height or cols>width:
        raise ValueError("Сетка больше изображения")
    chunks=[]
    for r in range(rows):
        for c in range(cols):
            x0,x1=c*width//cols,(c+1)*width//cols
            y0,y1=r*height//rows,(r+1)*height//rows
            chunks.append({"row":r,"col":c,"core":[x0,y0,x1,y1],
                "crop":[max(0,x0-overlap),max(0,y0-overlap),
                        min(width,x1+overlap),min(height,y1+overlap)]})
    return chunks

def classify_object(area, circularity, aspect_ratio,
                    brightness_ratio, brightness,
                    local_contrast, ellipticity,
                    thickness, inside_nebula, radius):
    if (
        area >= 12
        and radius >= 10
        and aspect_ratio >= 2.4
        and thickness <= 25
        and circularity <= 0.5
        and brightness_ratio >= 1.25
        and local_contrast >= 15
    ):
        if not inside_nebula:
            return "Комета"
        if (aspect_ratio >= 3.5 and thickness <= 12 and brightness_ratio >= 1.3 and local_contrast >= 25):
            return "Комета"
    if (3 <= area <= 100 and aspect_ratio <= 1.8 and circularity >= 0.6 and brightness >= 90 and local_contrast >= 20):
        if not inside_nebula or local_contrast >= 30:
            return "Звезда"
    if (
        20 <= area <= 500
        and radius <= 25
        and aspect_ratio <= 1.8
        and circularity >= 0.2
        and brightness >= 150
        and local_contrast >= 40
    ):
        return "Звезда"
    if inside_nebula:
        return None
    if (area >= 300 and circularity >= 0.7 and aspect_ratio <= 1.5 and local_contrast >= 20):
        return "Планета"
    if (
        area >= 1000
        and 1.3 <= aspect_ratio <= 2.5
        and 0.85 <= ellipticity <= 1.1
        and brightness >= 150
        and local_contrast >= 40
    ):
        return "Галактика"
    return None

def is_nebula(relative_area, circularity):
    return (0.015 <= relative_area <= 0.85 and circularity <= 0.8)

def is_star_field(count):
    return count >= 40

def load_gray(path):
    return cv2.cvtColor(load_rgb(path), cv2.COLOR_RGB2GRAY)

def find_contours(gray, factor=1.0, closing=False):
    threshold, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if factor != 1:
        _, binary = cv2.threshold(gray, max(5, threshold * factor), 255, cv2.THRESH_BINARY)
    if closing:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return contours

def get_moment_features(contour):
    m = cv2.moments(contour)
    if m["m00"] == 0:
        return 1.0, 0.0
    a = m["mu20"] / m["m00"]
    b = m["mu11"] / m["m00"]
    c = m["mu02"] / m["m00"]
    delta = sqrt((a - c) ** 2 + 4 * b ** 2)
    lambda1 = (a + c + delta) / 2
    lambda2 = (a + c - delta) / 2
    aspect = sqrt(max(lambda1, 0) / max(lambda2, 0.01))
    angle = 0.5 * atan2(2 * b, a - c)
    return max(1.0, aspect), angle

def get_brightness_ratio(fragment, mask, angle):
    yy, xx = np.nonzero(mask)
    if len(xx) < 5:
        return 1.0
    positions = xx * cos(angle) + yy * sin(angle)
    low, high = np.percentile(positions, [20, 80])
    pixels = fragment[yy, xx]
    first = pixels[positions <= low]
    middle = pixels[(positions > low) & (positions < high)]
    last = pixels[positions >= high]
    if not first.size or not middle.size or not last.size:
        return 1.0
    first = float(np.percentile(first, 90))
    middle = float(np.percentile(middle, 90))
    last = float(np.percentile(last, 90))
    head = max(first, last)
    tail = min(first, last)
    return head / max(1.0, middle, tail)

def make_object(object_type, x, y, radius, area, brightness, crop):
    return {
        "type": object_type,
        "x": int(round(x)),
        "y": int(round(y)),
        "radius": max(2, ceil(radius)),
        "area": round(float(area), 2),
        "brightness": round(float(brightness), 2),
        "crop": crop
    }

def inside_nebula(contour, crop, mask, image_shape):
    height, width = image_shape[:2]
    mh, mw = mask.shape
    points = contour.reshape(-1, 2)
    xs = ((points[:, 0] + crop["x"]) * mw // width).clip(0, mw - 1)
    ys = ((points[:, 1] + crop["y"]) * mh // height).clip(0, mh - 1)
    return np.mean(mask[ys, xs] > 0) >= 0.3

def analyze_contour(gray, contour, crop, nebula_mask, image_shape):
    area = cv2.contourArea(contour)
    if area < 3:
        return None
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return None
    circularity = 4 * np.pi * area / perimeter ** 2
    aspect, angle = get_moment_features(contour)
    (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
    ellipticity = 4 * area / (np.pi * rw * rh) if rw * rh else 0
    (cx, cy), radius = cv2.minEnclosingCircle(contour)
    thickness = area / max(1, 2 * radius)
    gx = cx + crop["x"]
    gy = cy + crop["y"]
    in_nebula = inside_nebula(contour, crop, nebula_mask, image_shape)
    x, y, w, h = cv2.boundingRect(contour)
    left = max(0, x - 5)
    top = max(0, y - 5)
    right = min(gray.shape[1], x + w + 5)
    bottom = min(gray.shape[0], y + h + 5)
    fragment = gray[top:bottom, left:right]
    mask = np.zeros(fragment.shape, dtype=np.uint8)
    local_contour = contour - np.array([left, top], dtype=np.int32)
    cv2.drawContours(mask, [local_contour], -1, 255, -1)
    brightness = cv2.mean(fragment, mask=mask)[0]
    background = fragment[mask == 0]
    contrast = brightness - float(background.mean()) if background.size else 0
    ratio = get_brightness_ratio(fragment, mask, angle) if aspect >= 2.2 else 1.0
    object_type = classify_object(
        area,
        circularity,
        aspect,
        ratio,
        brightness,
        contrast,
        ellipticity,
        thickness,
        in_nebula,
        radius
    )
    if object_type is None or object_type == "Звезда":
        if (
            area >= 8
            and 5 <= radius < 10
            and aspect >= 2.5
            and thickness <= 6
            and circularity <= 0.45
            and ratio >= 1.4
            and contrast >= 20
        ):
            if not in_nebula:
                object_type = "Комета"
            elif (aspect >= 3.5 and ratio >= 1.5 and contrast >= 30):
                object_type = "Комета"
    if object_type is None:
        return None
    obj = make_object(object_type, gx, gy, radius, area, brightness, crop["path"])
    obj.update({"circularity": round(float(circularity), 4),
                "aspect_ratio": round(float(aspect), 4),
                "bbox": [int(x+crop["x"]), int(y+crop["y"]), int(w), int(h)],
                "local_contrast": round(float(contrast), 2)})
    if object_type == "Комета":
        obj["angle"] = angle
    return obj

def detect_galaxies(small,sx,sy):
    blurred=cv2.GaussianBlur(small,(0,0),2)
    objects=[]
    for level in (105,145,185,215):
        _,binary=cv2.threshold(blurred,level,255,cv2.THRESH_BINARY)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)))
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area=cv2.contourArea(contour)
            if area<max(45,600/(sx*sy)):
                continue
            perimeter=cv2.arcLength(contour,True)
            aspect,_=get_moment_features(contour)
            circularity=4*np.pi*area/perimeter**2 if perimeter else 0
            (_, _),(rw,rh),_=cv2.minAreaRect(contour)
            hull_area=cv2.contourArea(cv2.convexHull(contour))
            if not (aspect<=4.2 and circularity>=0.3 and hull_area and area/hull_area>=0.75 and min(rw,rh)>=6):
                continue
            (cx,cy),radius=cv2.minEnclosingCircle(contour)
            pad=max(24,int(radius*5))
            x0,y0=max(0,int(cx)-pad),max(0,int(cy)-pad)
            x1,y1=min(small.shape[1],int(cx)+pad+1),min(small.shape[0],int(cy)+pad+1)
            fragment=blurred[y0:y1,x0:x1]
            local=contour-np.array([x0,y0],dtype=np.int32)
            core=np.zeros(fragment.shape,np.uint8)
            cv2.drawContours(core,[local],-1,255,-1)
            brightness=cv2.mean(fragment,mask=core)[0]
            background=float(np.percentile(fragment,40))
            contrast=brightness-background
            if brightness<135 or contrast<35:
                continue
            halo=None
            for factor in (0.12,0.22,0.35):
                _,binary_halo=cv2.threshold(fragment,max(16,background+factor*contrast),255,cv2.THRESH_BINARY)
                binary_halo=cv2.morphologyEx(binary_halo,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(7,7)))
                halos,_=cv2.findContours(binary_halo,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
                for candidate in halos:
                    halo_area=cv2.contourArea(candidate)
                    if not max(150,1.55*area)<=halo_area<=min(45*area,small.size*.85):
                        continue
                    if cv2.pointPolygonTest(candidate,(cx-x0,cy-y0),False)<0:
                        continue
                    halo_aspect,_=get_moment_features(candidate)
                    (_, _),(hw,hh),_=cv2.minAreaRect(candidate)
                    hull=cv2.contourArea(cv2.convexHull(candidate))
                    if not (1.12<=halo_aspect<=3.8 and min(hw,hh)>=12 and hull and halo_area/hull>=0.65):
                        continue
                    hx,hy,ww,hh=cv2.boundingRect(candidate)
                    if (hx==0 and x0>0 or hy==0 and y0>0 or hx+ww==fragment.shape[1] and x1<small.shape[1]
                            or hy+hh==fragment.shape[0] and y1<small.shape[0]):
                        continue
                    halo=candidate
                    break
                if halo is not None:
                    break
            if halo is None:
                continue
            (hx,hy),_=cv2.minEnclosingCircle(halo)
            points=halo.reshape(-1,2).astype(float)-[hx,hy]
            radius=float(np.max(np.hypot(points[:,0]*sx,points[:,1]*sy)))
            x,y,w,h=cv2.boundingRect(halo)
            polygon=cv2.approxPolyDP(halo,max(1,cv2.arcLength(halo,True)*0.004),True).reshape(-1,2)
            outline=[[int(round((px+x0)*sx)),int(round((py+y0)*sy))] for px,py in polygon]
            obj=make_object("Галактика",(hx+x0)*sx,(hy+y0)*sy,radius,cv2.contourArea(halo)*sx*sy,brightness,"Полное изображение")
            obj.update({"bbox":[int((x+x0)*sx),int((y+y0)*sy),ceil(w*sx),ceil(h*sy)],
                        "circularity":round(float(circularity),4),"aspect_ratio":round(float(aspect),4),
                        "local_contrast":round(float(contrast),2),"halo_outline":outline})
            objects.append(obj)
    result=[]
    for obj in sorted(objects,key=lambda o:o["radius"],reverse=True):
        if not any(hypot(obj["x"]-g["x"],obj["y"]-g["y"])<=g["radius"]*.4 for g in result):
            result.append(obj)
    return result

def detect_large_galaxy(small,sx,sy):
    sigma=max(3,min(12,min(small.shape)*.012))
    smooth=cv2.GaussianBlur(small,(0,0),sigma)
    background=float(np.percentile(smooth,10))
    peak=float(smooth.max())
    signal=peak-background
    if peak<140 or signal<65:
        return None
    size=small.size
    _,bright=cv2.threshold(smooth,max(125,background+.65*signal),255,cv2.THRESH_BINARY)
    cores,_=cv2.findContours(bright,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    nuclei=[]
    for core in cores:
        area=cv2.contourArea(core)
        if area>=max(25,size*.0005):
            (cx,cy),_=cv2.minEnclosingCircle(core)
            nuclei.append((area,cx,cy,core))
    if not nuclei:
        return None
    kernel_size=max(5,int(min(small.shape)*.025)|1)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(kernel_size,kernel_size))
    for factor in (.12,.2,.3):
        _,binary=cv2.threshold(smooth,max(14,background+factor*signal),255,cv2.THRESH_BINARY)
        binary=cv2.morphologyEx(binary,cv2.MORPH_CLOSE,kernel)
        contours,_=cv2.findContours(binary,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        for halo in sorted(contours,key=cv2.contourArea,reverse=True):
            area=cv2.contourArea(halo)
            if not size*.12<=area<=size*.97:
                continue
            hull=cv2.contourArea(cv2.convexHull(halo))
            aspect,_=get_moment_features(halo)
            if not hull or area/hull<.68 or aspect>4.5:
                continue
            m=cv2.moments(halo)
            if not m["m00"]:
                continue
            center_x,center_y=m["m10"]/m["m00"],m["m01"]/m["m00"]
            (hx,hy),radius=cv2.minEnclosingCircle(halo)
            mask=np.zeros(small.shape,np.uint8)
            cv2.drawContours(mask,[halo],-1,255,-1)
            for core_area,cx,cy,core in sorted(nuclei,key=lambda n:n[0],reverse=True):
                if not area*.001<=core_area<=area*.5:
                    continue
                if cv2.pointPolygonTest(halo,(cx,cy),False)<0 or hypot(cx-center_x,cy-center_y)>radius*.45:
                    continue
                core_mask=np.zeros(small.shape,np.uint8)
                cv2.drawContours(core_mask,[core],-1,255,-1)
                brightness=cv2.mean(smooth,mask=core_mask)[0]
                disk=cv2.subtract(mask,core_mask)
                if brightness-cv2.mean(smooth,mask=disk)[0]<35:
                    continue
                perimeter=cv2.arcLength(halo,True)
                if not perimeter:
                    continue
                points=halo.reshape(-1,2).astype(float)-[hx,hy]
                full_radius=float(np.max(np.hypot(points[:,0]*sx,points[:,1]*sy)))
                x,y,w,h=cv2.boundingRect(halo)
                poly=cv2.approxPolyDP(halo,max(1,perimeter*.004),True).reshape(-1,2)
                outline=[[int(round(px*sx)),int(round(py*sy))] for px,py in poly]
                obj=make_object("Галактика",hx*sx,hy*sy,full_radius,area*sx*sy,brightness,"Полное изображение")
                obj.update({"bbox":[int(x*sx),int(y*sy),ceil(w*sx),ceil(h*sy)],
                            "circularity":round(float(4*np.pi*area/perimeter**2),4),"aspect_ratio":round(float(aspect),4),
                            "local_contrast":round(float(brightness-background),2),"halo_outline":outline})
                return obj
    return None

def in_galaxy_halo(obj,galaxy,margin=0):
    if galaxy.get("halo_outline"):
        contour=np.array(galaxy["halo_outline"],np.float32).reshape(-1,1,2)
        return cv2.pointPolygonTest(contour,(float(obj["x"]),float(obj["y"])),True)>=-margin
    return hypot(obj["x"]-galaxy["x"],obj["y"]-galaxy["y"])<=galaxy["radius"]+margin

def part_of_galaxy(obj,galaxy):
    if obj["type"]=="Комета" and galaxy.get("halo_outline"):
        return in_galaxy_halo(obj,galaxy,max(3,galaxy["radius"]*.035))
    return (obj["type"] in ("Галактика","Планета","Комета")
            and hypot(obj["x"]-galaxy["x"],obj["y"]-galaxy["y"])<=galaxy["radius"]*.7
            and obj["radius"]<=galaxy["radius"]*1.3)

def detect_extended_objects(image_path):
    gray = load_gray(image_path)
    height, width = gray.shape
    scale = min(1.0, 1000 / max(width, height))
    small = cv2.resize(gray, (max(1, int(width * scale)), max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(small, (0, 0), 12)
    contours = find_contours(blurred, factor=0.65, closing=True)
    mask = np.zeros_like(small)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    sx = width / small.shape[1]
    sy = height / small.shape[0]
    galaxies = detect_galaxies(small,sx,sy)
    dominant=detect_large_galaxy(small,sx,sy)
    if dominant is not None and not any(in_galaxy_halo(dominant,g) and g["area"]>=dominant["area"]*.8 for g in galaxies):
        galaxies=[g for g in galaxies if not in_galaxy_halo(g,dominant)]
        galaxies.append(dominant)
    objects = list(galaxies)
    for contour in contours:
        if any(cv2.pointPolygonTest(contour,(g["x"]/sx,g["y"]/sy),False)>=0 for g in galaxies):
            continue
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter == 0:
            continue
        relative_area = area / small.size
        circularity = 4 * np.pi * area / perimeter ** 2
        if not is_nebula(relative_area, circularity):
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        local_mask = np.zeros_like(small)
        cv2.drawContours(local_mask, [contour], -1, 255, -1)
        ring = cv2.subtract(cv2.dilate(local_mask, kernel), local_mask)
        if not np.any(ring) or cv2.mean(blurred, mask=local_mask)[0] - cv2.mean(blurred, mask=ring)[0] < 10:
            continue
        cv2.drawContours(mask, [contour], -1, 255, -1)
        brightness = cv2.mean(small, mask=local_mask)[0]
        objects.append(make_object(
            "Туманность",
            cx * sx,
            cy * sy,
            radius * max(sx, sy),
            area * sx * sy,
            brightness,
            "Полное изображение"
        ))
    mask = cv2.dilate(mask, kernel)
    return objects, mask

def detect_objects(crop, nebula_mask, image_shape):
    rgb = load_rgb(crop["path"])
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    background = cv2.GaussianBlur(gray, (0, 0), 12)
    difference = cv2.subtract(blurred, background)
    mh, mw = nebula_mask.shape
    full_h, full_w = image_shape[:2]
    xs = ((np.arange(width) + crop["x"]) * mw // full_w).clip(0, mw - 1)
    ys = ((np.arange(height) + crop["y"]) * mh // full_h).clip(0, mh - 1)
    local_mask = nebula_mask[np.ix_(ys, xs)]
    prepared = np.where(local_mask > 0, difference, blurred).astype(np.uint8)
    objects = []
    for contour in find_contours(prepared):
        obj = analyze_contour(gray, contour, crop, nebula_mask, image_shape)
        if obj is not None:
            objects.append(obj)
    for contour in find_contours(difference, factor=0.8):
        obj = analyze_contour(gray, contour, crop, nebula_mask, image_shape)
        if obj is not None and obj["type"] in ("Звезда", "Комета"):
            objects.append(obj)
    color_gray = np.max(rgb, axis=2)
    color_background = cv2.GaussianBlur(color_gray, (0, 0), 8)
    color_difference = cv2.subtract(color_gray, color_background)
    for contour in find_contours(color_difference, factor=0.8):
        area = cv2.contourArea(contour)
        if not 8 <= area <= 500:
            continue
        _, radius = cv2.minEnclosingCircle(contour)
        if not 5 <= radius <= 35:
            continue
        obj = analyze_contour(color_gray, contour, crop, nebula_mask, image_shape)
        if obj is not None and obj["type"] == "Комета":
            objects.append(obj)
    return merge_objects(objects)

def detect_comet_candidates(image_path, nebula_mask):
    rgb = load_rgb(image_path)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    color_gray = np.max(rgb, axis=2)
    objects = []
    crop = {"x": 0, "y": 0}
    for source, min_length in ((gray, 200), (color_gray, 500)):
        blurred = cv2.GaussianBlur(source, (5, 5), 0)
        background = cv2.GaussianBlur(blurred, (101, 101), 0)
        difference = cv2.subtract(blurred, background)
        threshold, _ = cv2.threshold(difference, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        _, binary = cv2.threshold(difference, max(5, threshold), 255, cv2.THRESH_BINARY)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 500:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(contour)
            length = max(rw, rh)
            thickness = min(rw, rh)
            if thickness == 0:
                continue
            aspect = length / thickness
            if length < min_length or aspect < 3:
                continue
            if inside_nebula(contour, crop, nebula_mask, gray.shape):
                if aspect < 5:
                    continue
            (cx, cy), radius = cv2.minEnclosingCircle(contour)
            _, angle = get_moment_features(contour)
            x, y, w, h = cv2.boundingRect(contour)
            fragment = source[y:y + h, x:x + w]
            mask = np.zeros(fragment.shape, dtype=np.uint8)
            local_contour = contour - np.array([x, y], dtype=np.int32)
            cv2.drawContours(mask, [local_contour], -1, 255, -1)
            brightness = cv2.mean(fragment, mask=mask)[0]
            if get_brightness_ratio(fragment,mask,angle)<1.25:
                continue
            obj = make_object("Комета", cx, cy, radius, area, brightness, "Полное изображение")
            obj["angle"] = angle
            objects.append(obj)
    return merge_objects(objects)

def merge_objects(objects):
    result = []
    groups = {}
    comets = []
    cell_size = 50
    objects = sorted(objects, key=lambda obj: obj["radius"], reverse=True)
    for obj in objects:
        x, y = obj["x"], obj["y"]
        radius = obj["radius"]
        kind = obj["type"]
        duplicate = False
        if kind == "Комета":
            for other in comets:
                if "angle" not in obj or "angle" not in other:
                    continue
                angle_diff = abs(obj["angle"] - other["angle"]) % np.pi
                angle_diff = min(angle_diff, np.pi - angle_diff)
                if angle_diff > np.radians(15):
                    continue
                dx = x - other["x"]
                dy = y - other["y"]
                angle = other["angle"]
                perpendicular = abs(-dx * sin(angle) + dy * cos(angle))
                longitudinal = abs(dx * cos(angle) + dy * sin(angle))
                if (perpendicular <= 8 and longitudinal + radius <= other["radius"] + 5):
                    duplicate = True
                    break
                if (perpendicular <= 8 and longitudinal <= other["radius"] * 0.3 and radius / other["radius"] >= 0.5):
                    duplicate = True
                    break
            if not duplicate:
                result.append(obj)
                comets.append(obj)
            continue
        limit = max(2, radius * 0.5)
        left = int((x - limit) // cell_size)
        right = int((x + limit) // cell_size)
        top = int((y - limit) // cell_size)
        bottom = int((y + limit) // cell_size)
        duplicate = any(
            hypot(
                x - other["x"],
                y - other["y"]
            ) <= limit
            and radius / other["radius"] >= 0.5
            for row in range(top, bottom + 1)
            for col in range(left, right + 1)
            for other in groups.get((kind, col, row), [])
        )
        if not duplicate:
            result.append(obj)
            key = kind, x // cell_size, y // cell_size
            groups.setdefault(key, []).append(obj)
    return result

def detect_star_fields(objects, image_shape):
    height, width = image_shape[:2]
    stars = [obj for obj in objects if obj["type"] == "Звезда"]
    if not is_star_field(len(stars)):
        return objects
    step = 10
    rows = (height + step - 1) // step
    cols = (width + step - 1) // step
    density = np.zeros((rows, cols), dtype=np.float32)
    for star in stars:
        x = star["x"] // step
        y = star["y"] // step
        if 0 <= x < cols and 0 <= y < rows:
            density[y, x] += 1
    density = cv2.GaussianBlur(density, (0, 0), 10)
    threshold = density.mean() + 0.5 * density.std()
    binary = np.where(density > threshold, 255, 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    _, labels = cv2.connectedComponents(binary)
    groups = {}
    for star in stars:
        x = star["x"] // step
        y = star["y"] // step
        if not (0 <= x < cols and 0 <= y < rows):
            continue
        label = labels[y, x]
        if label != 0:
            groups.setdefault(label, []).append(star)
    fields = []
    for group in groups.values():
        if not is_star_field(len(group)):
            continue
        points = np.array([[s["x"], s["y"]] for s in group], dtype=np.float32)
        (cx, cy), radius = cv2.minEnclosingCircle(points)
        if np.pi * radius ** 2 > width * height * 0.6:
            continue
        brightness = np.mean([s["brightness"] for s in group])
        fields.append(make_object(
            "Звёздное поле",
            cx, cy, radius + 2,
            np.pi * (radius + 2) ** 2,
            brightness,
            "Полное изображение"
        ))
    result = []
    for obj in objects:
        if obj["type"] == "Звезда":
            inside = any(hypot(obj["x"] - field["x"], obj["y"] - field["y"]) <= field["radius"] for field in fields)
            if inside:
                continue
        result.append(obj)
    return result + fields

def touches(box,core,width,height):
    x0,y0,x1,y1=box
    a,b,c,d=core
    return ((a>0 and x0-2<=a<=x1+2) or (c<width and x0-2<=c<=x1+2)
         or (b>0 and y0-2<=b<=y1+2) or (d<height and y0-2<=d<=y1+2))

def box_of(obj):
    if "bbox" in obj:
        x,y,w,h=obj["bbox"]
        return [x,y,x+w,y+h]
    x,y,r=obj["x"],obj["y"],obj["radius"]
    return [x-r,y-r,x+r+1,y+r+1]

def intersects(a,b,pad=3):
    return (a[0]<=b[2]+pad and b[0]<=a[2]+pad and a[1]<=b[3]+pad and b[1]<=a[3]+pad)

def merge_boxes(boxes):
    merged=[]
    for box in boxes:
        box=list(box)
        i=0
        while i<len(merged):
            other=merged[i]
            if intersects(box,other):
                box=[min(box[0],other[0]),min(box[1],other[1]), max(box[2],other[2]),max(box[3],other[3])]
                merged.pop(i)
                i=0
            else:
                i+=1
        merged.append(box)
    return sorted(merged)

def dedup(objects):
    return merge_objects(objects)

class Pipeline:
    def __init__(self,task_id,job_id,token):
        self.s3=results()
        stage_seq=task_id.split(":",1)[1].replace(":","-")
        self.base=f"jobs/{job_id}/{stage_seq}/attempt-{token}"
        self.job_id=job_id

    def save(self,name,data,kind="application/octet-stream"):
        key=f"{self.base}/{name}"
        put(self.s3,RESULTS,key,data,kind)
        return key

    def save_json(self,name,obj):
        return self.save(name,json.dumps(obj,ensure_ascii=False,allow_nan=False).encode(),"application/json")

    def get(self,key):
        return get(self.s3,RESULTS,key)

    def json(self,key):
        return json.loads(self.get(key))

    def inputs(self,prep,directory):
        path=Path(directory)/"adjusted.png"
        path.write_bytes(self.get(prep["adjusted"]))
        mask=cv2.imdecode(np.frombuffer(self.get(prep["mask"]),np.uint8),cv2.IMREAD_GRAYSCALE)
        rgb=load_rgb(path)
        return path,rgb,mask

    def prepare(self,p):
        data=storage_call("/images/"+p["image_id"],timeout=25)
        rgb=preview(decode(data),p["params"])
        h,w=rgb.shape[:2]
        chunks=grid(w,h,p["params"]["rows"],p["params"]["cols"])
        uniform=int(rgb.max())-int(rgb.min())==0 or np.all(rgb==rgb[0,0])
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"adjusted.png"
            encoded=png(rgb)
            path.write_bytes(encoded)
            if uniform:
                extended,mask=[],np.zeros((h,w),np.uint8)
            else:
                extended,mask=detect_extended_objects(path)
        return {"image_id":p["image_id"],"params":p["params"],"width":w,"height":h,
                "chunks":chunks,"uniform":bool(uniform),
                "adjusted":self.save("adjusted.png",encoded,"image/png"),
                "mask":self.save("nebula-mask.png",mask_png(mask),"image/png"),
                "extended":self.save_json("extended.json",extended)}

    def chunk(self,p):
        prep,chunk=p["prep"],p["chunk"]
        x0,y0,x1,y1=chunk["crop"]
        core=chunk["core"]
        h,w=prep["height"],prep["width"]
        objects,regions=[],[]
        if not prep["uniform"]:
            with tempfile.TemporaryDirectory() as d:
                _,rgb,mask=self.inputs(prep,d)
                cut=rgb[y0:y1,x0:x1]
                path=Path(d)/"crop.png"
                path.write_bytes(png(cut))
                raw=detect_objects({"path":str(path),"x":x0,"y":y0},mask,(h,w))
                for obj in raw:
                    obj["crop"]=f'{chunk["row"]},{chunk["col"]}'
                    box=box_of(obj)
                    if touches(box,core,w,h):
                        regions.append(box)
                    elif core[0]<=obj["x"]<core[2] and core[1]<=obj["y"]<core[3]:
                        objects.append(obj)
                gray=cv2.cvtColor(cut,cv2.COLOR_RGB2GRAY)
                if int(gray.max())-int(gray.min())>=12:
                    for contour in find_contours(cv2.GaussianBlur(gray,(3,3),0)):
                        if cv2.contourArea(contour)<8:
                            continue
                        x,y,cw,ch=cv2.boundingRect(contour)
                        if cw*ch>=gray.size*.9:
                            continue
                        box=[x+x0,y+y0,x+x0+cw,y+y0+ch]
                        if touches(box,core,w,h):
                            regions.append(box)
        log("CHUNK_DETECTED",job_id=self.job_id,row=chunk["row"],col=chunk["col"],
            objects=len(objects),boundary_candidates=len(regions))
        return {"key":self.save_json("chunk.json",{"objects":objects,"regions":regions})}

    def merge(self,p):
        objects,boxes=[],[]
        for part in p["parts"]:
            result=self.json(part["key"])
            objects.extend(result["objects"])
            boxes.extend(result["regions"])
        regions=merge_boxes(boxes)

        def center_inside(o,b):
            return b[0]-3<=o["x"]<=b[2]+3 and b[1]-3<=o["y"]<=b[3]+3
        objects=[o for o in objects if not any(center_inside(o,b) for b in regions)]
        log("MERGE_REGIONS",job_id=self.job_id,regions=regions)
        return {"regions":regions,"key":self.save_json("interior.json",dedup(objects))}

    def classify(self,p):
        prep=p["prep"]
        a,b,c,d=p["region"]
        h,w=prep["height"],prep["width"]
        x0,y0,x1,y1=max(0,a-20),max(0,b-20),min(w,c+20),min(h,d+20)
        with tempfile.TemporaryDirectory() as tmp:
            _,rgb,mask=self.inputs(prep,tmp)
            path=Path(tmp)/"region.png"
            path.write_bytes(png(rgb[y0:y1,x0:x1]))
            raw=detect_objects({"path":str(path),"x":x0,"y":y0},mask,(h,w))
            objects=[o for o in raw if a-3<=o["x"]<=c+3 and b-3<=o["y"]<=d+3]
            for obj in objects:
                obj["crop"]="Граничная область"
        log("CLASSIFY_REGION",job_id=self.job_id,region=p["region"],objects=len(objects))
        return {"key":self.save_json("region.json",dedup(objects))}

    def assemble(self,p):
        prep=p["prep"]
        with tempfile.TemporaryDirectory() as d:
            path,rgb,mask=self.inputs(prep,d)
            objects=self.json(p["merge"]["key"])
            for part in p["classified"]:
                objects.extend(self.json(part["key"]))
            if not prep["uniform"]:
                objects.extend(detect_comet_candidates(path,mask))
            extended=self.json(prep.get("extended") or prep["nebulae"])
            galaxies=[g for g in extended if g["type"]=="Галактика"]
            objects=[o for o in objects if not any(part_of_galaxy(o,g) for g in galaxies)]
            objects=dedup(objects+extended)
            internal_stars=[o for o in objects if o["type"]=="Звезда" and any(in_galaxy_halo(o,g) for g in galaxies)]
            internal_ids={id(o) for o in internal_stars}
            objects=detect_star_fields([o for o in objects if id(o) not in internal_ids],rgb.shape)+internal_stars
        for obj in objects:
            obj.setdefault("bbox",[int(v) for v in [obj["x"]-obj["radius"],obj["y"]-obj["radius"],
                                                    2*obj["radius"],2*obj["radius"]]])
            obj.setdefault("circularity",None)
            obj.setdefault("aspect_ratio",None)
        objects=sorted(objects,key=lambda o:(o["y"],o["x"]))
        draw_objects(rgb,objects)
        report={"analysis_version":ANALYSIS_VERSION,"job_id":self.job_id,"image_id":prep["image_id"],"params":prep["params"],
                "width":prep["width"],"height":prep["height"],"counts":dict(Counter(o["type"] for o in objects)),
                "objects":objects,"message":"Объекты, соответствующие критериям обнаружения, не найдены" if not objects
                else f"Найдено объектов: {len(objects)}"}
        return {"image":self.save("image.png",png(rgb),"image/png"),
                "report":self.save_json("report.json",report),"count":len(objects)}

    def run(self,stage,payload):
        return {"PREPARE_IMAGE":self.prepare,"PROCESS_CHUNK":self.chunk,
                "MERGE_REGIONS":self.merge,"CLASSIFY_REGION":self.classify,
                "ASSEMBLE_IMAGE":self.assemble}[stage](payload)

WORKER=os.getenv("WORKER_ID","worker-1")
HOLD=Path("/tmp/demo-task-hold")

def call(action,body):
    return request(MASTER+"/internal/"+action,body,timeout=4)

def process(task,redelivered):
    log("TASK_DELIVERY",worker=WORKER,task_id=task,redelivered=redelivered)
    acquired=call("acquire",{"task_id":task,"worker":WORKER})
    if acquired["state"]!="acquired":
        log("DELIVERY_SKIPPED",task_id=task,worker=WORKER,state=acquired["state"])
        return True
    stage=acquired["stage"]
    token=acquired["token"]
    attempt={"task_id":task,"token":token,"worker":WORKER}
    done=threading.Event()
    def renew():
        while not done.wait(RENEW):
            try:
                if not call("renew",attempt)["ok"]:
                    log("LEASE_LOST",task_id=task,worker=WORKER,fencing_token=token)
                    return
            except Exception as e:
                log("LEASE_RENEW_ERROR",task_id=task,error=str(e))
    heartbeat=threading.Thread(target=renew,daemon=True)
    heartbeat.start()
    try:
        log("TASK_START",task_id=task,stage=stage,worker=WORKER,fencing_token=token,ts=time.time())
        try:
            result=Pipeline(task,acquired["job_id"],token).run(stage,acquired["payload"])
            error=None
        except Exception as e:
            result,error=None,str(e)
        if DEMO and stage=="PROCESS_CHUNK" and not error:
            time.sleep(1.5)
            if WORKER=="worker-1" and HOLD.exists():
                log("TASK_HELD",task_id=task,stage=stage,worker=WORKER,fencing_token=token,ts=time.time())
                while HOLD.exists():
                    time.sleep(.1)
        if not call("check",attempt)["ok"]:
            log("CHECK_LEASE_DENIED",task_id=task,worker=WORKER,fencing_token=token)
            return True
        reply=call("complete",dict(attempt,result=result,error=error))
        log("TASK_END",task_id=task,stage=stage,worker=WORKER,fencing_token=token,
            accepted=reply["ok"],error=error,ts=time.time())
        return True
    finally:
        done.set()
        heartbeat.join(timeout=5)

def main():
    signal.signal(signal.SIGTERM,lambda *_:os._exit(0))
    while True:
        connection=None
        active=None
        try:
            connection,channel=connect()
            channel.basic_qos(prefetch_count=1)
            def receive(ch,method,properties,body,conn=connection):
                nonlocal active
                def deliver():
                    ack=False
                    try:
                        ack=process(json.loads(body)["task_id"],method.redelivered)
                    except Exception as e:
                        log("TASK_RETRY",worker=WORKER,error=str(e))
                        time.sleep(.5)
                    def finish():
                        if ch.is_open:
                            if ack:
                                ch.basic_ack(delivery_tag=method.delivery_tag)
                            else:
                                ch.basic_nack(delivery_tag=method.delivery_tag,requeue=True)
                    try:
                        conn.add_callback_threadsafe(finish)
                    except Exception:
                        pass
                active=threading.Thread(target=deliver,daemon=True)
                active.start()
            channel.basic_consume(queue=QUEUE,on_message_callback=receive,auto_ack=False)
            log("WORKER_READY",worker=WORKER,prefetch_count=1,analysis_version=ANALYSIS_VERSION)
            channel.start_consuming()
        except Exception as e:
            log("AMQP_RECONNECT",worker=WORKER,error=str(e))
            time.sleep(1)
        finally:
            if connection and connection.is_open:
                try:
                    connection.close()
                except Exception:
                    pass
            if active is not None:
                active.join()

if __name__=="__main__":
    main()
