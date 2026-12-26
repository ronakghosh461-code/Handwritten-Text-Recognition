/**
 * Browser-side Image Processing Pipeline (JS port of src/preprocessing.py).
 * Handles canvas drawings, uploaded paper photos, and live camera captures
 * completely client-side with zero backend server required.
 */

const InkPreprocess = (() => {
  const NORM_MEAN = 0.1307;
  const NORM_STD = 0.3081;

  function sourceToGrayscale(source, maxDim = 800) {
    const srcW = source.naturalWidth || source.videoWidth || source.width;
    const srcH = source.naturalHeight || source.videoHeight || source.height;
    const scale = Math.max(srcW, srcH) > maxDim ? maxDim / Math.max(srcW, srcH) : 1.0;
    const w = Math.max(1, Math.round(srcW * scale));
    const h = Math.max(1, Math.round(srcH * scale));

    const off = document.createElement('canvas');
    off.width = w;
    off.height = h;
    const octx = off.getContext('2d');
    octx.fillStyle = '#ffffff';
    octx.fillRect(0, 0, w, h);
    octx.drawImage(source, 0, 0, w, h);

    const rgba = octx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let i = 0, p = 0; i < gray.length; i++, p += 4) {
      gray[i] = Math.round(0.299 * rgba[p] + 0.587 * rgba[p + 1] + 0.114 * rgba[p + 2]);
    }
    return { gray, width: w, height: h };
  }

  function otsuThreshold(gray) {
    const hist = new Float64Array(256);
    const total = gray.length;
    if (total === 0) return 127;
    for (let i = 0; i < total; i++) hist[gray[i]]++;

    let sumAll = 0;
    for (let t = 0; t < 256; t++) sumAll += t * hist[t];

    let sumB = 0;
    let wB = 0;
    let maxVar = -1;
    let sumPeakIdx = 0;
    let countPeak = 0;

    for (let t = 0; t < 256; t++) {
      wB += hist[t];
      if (wB === 0) continue;
      const wF = total - wB;
      if (wF === 0) break;
      sumB += t * hist[t];
      const mB = sumB / wB;
      const mF = (sumAll - sumB) / wF;
      const between = wB * wF * (mB - mF) * (mB - mF);
      if (between > maxVar + 1e-9) {
        maxVar = between;
        sumPeakIdx = t;
        countPeak = 1;
      } else if (Math.abs(between - maxVar) <= 1e-9) {
        sumPeakIdx += t;
        countPeak++;
      }
    }
    if (maxVar <= 0) return 127;
    return Math.round(sumPeakIdx / countPeak);
  }

  // Fast separable morphological 1D dilation/erosion for greyClosing
  function filter1D(arr, w, h, radius, isMax) {
    const tmp = new Uint8Array(w * h);
    const out = new Uint8Array(w * h);
    for (let y = 0; y < h; y++) {
      const row = y * w;
      for (let x = 0; x < w; x++) {
        const x0 = Math.max(0, x - radius);
        const x1 = Math.min(w - 1, x + radius);
        let best = arr[row + x0];
        for (let k = x0 + 1; k <= x1; k++) {
          const v = arr[row + k];
          if (isMax ? v > best : v < best) best = v;
        }
        tmp[row + x] = best;
      }
    }
    for (let x = 0; x < w; x++) {
      for (let y = 0; y < h; y++) {
        const y0 = Math.max(0, y - radius);
        const y1 = Math.min(h - 1, y + radius);
        let best = tmp[y0 * w + x];
        for (let k = y0 + 1; k <= y1; k++) {
          const v = tmp[k * w + x];
          if (isMax ? v > best : v < best) best = v;
        }
        out[y * w + x] = best;
      }
    }
    return out;
  }

  function greyClosing(gray, w, h, kSize) {
    const r = Math.max(1, Math.floor(kSize / 2));
    const dilated = filter1D(gray, w, h, r, true);
    return filter1D(dilated, w, h, r, false);
  }

  function percentile(arr, p) {
    const sampleStep = Math.max(1, Math.floor(arr.length / 8000));
    const vals = [];
    for (let i = 0; i < arr.length; i += sampleStep) vals.push(arr[i]);
    vals.sort((a, b) => a - b);
    const idx = Math.min(vals.length - 1, Math.max(0, Math.floor((p / 100) * (vals.length - 1))));
    return vals[idx];
  }

  function labelComponents(mask, w, h) {
    const labels = new Int32Array(w * h);
    const counts = [0];
    const boxes = [null];
    const stack = new Int32Array(w * h);
    let nextId = 1;

    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const idx = y * w + x;
        if (!mask[idx] || labels[idx] !== 0) continue;

        const id = nextId++;
        labels[idx] = id;
        let sp = 0;
        stack[sp++] = idx;
        let cnt = 0;
        let minX = x, maxX = x, minY = y, maxY = y;

        while (sp > 0) {
          const cur = stack[--sp];
          const cy = (cur / w) | 0;
          const cx = cur - cy * w;
          cnt++;
          if (cx < minX) minX = cx;
          if (cx > maxX) maxX = cx;
          if (cy < minY) minY = cy;
          if (cy > maxY) maxY = cy;

          for (let dy = -1; dy <= 1; dy++) {
            const ny = cy + dy;
            if (ny < 0 || ny >= h) continue;
            for (let dx = -1; dx <= 1; dx++) {
              if (dx === 0 && dy === 0) continue;
              const nx = cx + dx;
              if (nx < 0 || nx >= w) continue;
              const nIdx = ny * w + nx;
              if (mask[nIdx] && labels[nIdx] === 0) {
                labels[nIdx] = id;
                stack[sp++] = nIdx;
              }
            }
          }
        }
        counts.push(cnt);
        boxes.push({ x: minX, y: minY, w: maxX - minX + 1, h: maxY - minY + 1 });
      }
    }
    return { labels, counts, boxes, numComp: nextId - 1 };
  }

  function extractPhotoInk(gray, w, h) {
    let k = Math.max(15, Math.round(Math.min(w, h) * 0.03) | 1);
    k = Math.min(k, 23);
    const closed = greyClosing(gray, w, h, k);

    // Border median check for bright paper on darker desk/table
    const border = [];
    for (let x = 0; x < w; x++) {
      border.push(gray[x], gray[(h - 1) * w + x]);
    }
    for (let y = 0; y < h; y++) {
      border.push(gray[y * w], gray[y * w + w - 1]);
    }
    border.sort((a, b) => a - b);
    const borderMedian = border[Math.floor(border.length / 2)];
    const p15 = percentile(closed, 15);
    const p75 = percentile(closed, 75);
    const p85 = percentile(closed, 85);

    let paperMask = null;
    if (borderMedian < p75 - 40 && p85 - p15 > 55) {
      const paperTh = otsuThreshold(closed);
      const rawPaper = new Uint8Array(w * h);
      for (let i = 0; i < rawPaper.length; i++) rawPaper[i] = closed[i] >= paperTh ? 1 : 0;
      const { labels, counts, numComp } = labelComponents(rawPaper, w, h);
      if (numComp > 0) {
        let bestId = 1;
        for (let i = 2; i <= numComp; i++) {
          if (counts[i] > counts[bestId]) bestId = i;
        }
        paperMask = new Uint8Array(w * h);
        for (let i = 0; i < paperMask.length; i++) paperMask[i] = labels[i] === bestId ? 1 : 0;
        // Erode slightly to drop paper-table boundary
        paperMask = filter1D(paperMask, w, h, 4, false);
      }
    }

    const rawInk = new Float32Array(w * h);
    for (let i = 0; i < rawInk.length; i++) {
      if (paperMask && !paperMask[i]) continue;
      const diff = closed[i] - gray[i];
      rawInk[i] = diff >= 18 ? diff : 0;
    }

    const peak = percentile(rawInk, 99.8);
    const out = new Uint8Array(w * h);
    const scale = peak > 10 ? 255.0 / peak : 1.0;
    for (let i = 0; i < out.length; i++) {
      out[i] = Math.min(255, Math.max(0, Math.round(rawInk[i] * scale)));
    }
    return out;
  }

  function autoInvertToWhiteOnBlack(gray, w, h) {
    const border = [];
    for (let x = 0; x < w; x++) {
      border.push(gray[x], gray[(h - 1) * w + x]);
    }
    for (let y = 0; y < h; y++) {
      border.push(gray[y * w], gray[y * w + w - 1]);
    }
    let sum = 0;
    for (let i = 0; i < border.length; i++) sum += border[i];
    const mean = sum / border.length;
    let varSum = 0;
    for (let i = 0; i < border.length; i++) varSum += (border[i] - mean) ** 2;
    const borderStd = Math.sqrt(varSum / border.length);

    let midtones = 0;
    let overallSum = 0;
    for (let i = 0; i < gray.length; i++) {
      const v = gray[i];
      overallSum += v;
      if (v > 35 && v < 215) midtones++;
    }
    const midtoneFrac = midtones / gray.length;
    if ((borderStd > 12 || midtoneFrac > 0.25) && Math.min(w, h) >= 48) {
      return extractPhotoInk(gray, w, h);
    }

    border.sort((a, b) => a - b);
    const borderMedian = border[Math.floor(border.length / 2)];
    const overallMean = overallSum / gray.length;
    const invert = borderMedian > 127 || overallMean > 140;

    const inv = new Uint8Array(gray.length);
    for (let i = 0; i < gray.length; i++) {
      inv[i] = invert ? 255 - gray[i] : gray[i];
    }

    const bgFloor = percentile(inv, 15);
    if (bgFloor > 2) {
      const scale = 255.0 / Math.max(1, 255 - bgFloor);
      for (let i = 0; i < inv.length; i++) {
        inv[i] = Math.min(255, Math.max(0, Math.round((inv[i] - bgFloor) * scale)));
      }
    }
    return inv;
  }

  function binarizeHandwriting(inv, w, h, minArea = 5) {
    let maxV = 0;
    for (let i = 0; i < inv.length; i++) if (inv[i] > maxV) maxV = inv[i];
    const mask = new Uint8Array(w * h);
    if (maxV < 15) return mask;

    const thresh = Math.max(20, otsuThreshold(inv));
    for (let i = 0; i < inv.length; i++) mask[i] = inv[i] >= thresh ? 1 : 0;

    if (minArea > 1) {
      const { labels, counts, numComp } = labelComponents(mask, w, h);
      if (numComp > 0) {
        for (let i = 0; i < mask.length; i++) {
          const id = labels[i];
          mask[i] = id > 0 && counts[id] >= minArea ? 255 : 0;
        }
      }
    } else {
      for (let i = 0; i < mask.length; i++) mask[i] = mask[i] ? 255 : 0;
    }
    return mask;
  }

  function deskewCrop(crop, w, h, maxSkew = 0.45) {
    let total = 0, sumX = 0, sumY = 0;
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        const v = crop[y * w + x];
        if (v > 0) {
          total += v;
          sumX += x * v;
          sumY += y * v;
        }
      }
    }
    if (total <= 1e-5) return crop;
    const cx = sumX / total;
    const cy = sumY / total;

    let mu02 = 0, mu11 = 0;
    for (let y = 0; y < h; y++) {
      const dy = y - cy;
      for (let x = 0; x < w; x++) {
        const v = crop[y * w + x];
        if (v > 0) {
          mu02 += dy * dy * v;
          mu11 += (x - cx) * dy * v;
        }
      }
    }
    if (Math.abs(mu02) < 1e-3) return crop;
    const skew = Math.max(-maxSkew, Math.min(maxSkew, mu11 / mu02));
    if (Math.abs(skew) < 0.03) return crop;

    const out = new Float32Array(w * h);
    for (let y = 0; y < h; y++) {
      const shift = skew * (y - cy);
      for (let x = 0; x < w; x++) {
        const srcX = x + shift;
        const x0 = Math.floor(srcX);
        const x1 = x0 + 1;
        const fx = srcX - x0;
        let val = 0;
        if (x0 >= 0 && x0 < w) val += crop[y * w + x0] * (1 - fx);
        if (x1 >= 0 && x1 < w) val += crop[y * w + x1] * fx;
        out[y * w + x] = val;
      }
    }
    return out;
  }

  function resizeBilinear(src, sw, sh, dw, dh) {
    const dst = new Float32Array(dw * dh);
    for (let y = 0; y < dh; y++) {
      const sy = ((y + 0.5) * sh) / dh - 0.5;
      const y0 = Math.max(0, Math.min(sh - 1, Math.floor(sy)));
      const y1 = Math.max(0, Math.min(sh - 1, y0 + 1));
      const fy = Math.max(0, sy - y0);
      for (let x = 0; x < dw; x++) {
        const sx = ((x + 0.5) * sw) / dw - 0.5;
        const x0 = Math.max(0, Math.min(sw - 1, Math.floor(sx)));
        const x1 = Math.max(0, Math.min(sw - 1, x0 + 1));
        const fx = Math.max(0, sx - x0);
        const v00 = src[y0 * sw + x0];
        const v01 = src[y0 * sw + x1];
        const v10 = src[y1 * sw + x0];
        const v11 = src[y1 * sw + x1];
        dst[y * dw + x] = (v00 * (1 - fx) + v01 * fx) * (1 - fy) + (v10 * (1 - fx) + v11 * fx) * fy;
      }
    }
    return dst;
  }

  function normalizeTo28x28(patch, pw, ph, deskew = true) {
    let minX = pw, maxX = -1, minY = ph, maxY = -1;
    for (let y = 0; y < ph; y++) {
      for (let x = 0; x < pw; x++) {
        if (patch[y * pw + x] > 15) {
          if (x < minX) minX = x;
          if (x > maxX) maxX = x;
          if (y < minY) minY = y;
          if (y > maxY) maxY = y;
        }
      }
    }
    if (maxX < minX) return new Uint8Array(28 * 28);

    let cw = maxX - minX + 1;
    let ch = maxY - minY + 1;
    let crop = new Float32Array(cw * ch);
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) crop[y * cw + x] = patch[(minY + y) * pw + (minX + x)];
    }

    if (deskew && Math.min(cw, ch) >= 6) {
      const pad = 4;
      const pw2 = cw + pad * 2;
      const ph2 = ch + pad * 2;
      const padded = new Float32Array(pw2 * ph2);
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) padded[(y + pad) * pw2 + (x + pad)] = crop[y * cw + x];
      }
      const deskewed = deskewCrop(padded, pw2, ph2);
      let dMinX = pw2, dMaxX = -1, dMinY = ph2, dMaxY = -1;
      for (let y = 0; y < ph2; y++) {
        for (let x = 0; x < pw2; x++) {
          if (deskewed[y * pw2 + x] > 10) {
            if (x < dMinX) dMinX = x;
            if (x > dMaxX) dMaxX = x;
            if (y < dMinY) dMinY = y;
            if (y > dMaxY) dMaxY = y;
          }
        }
      }
      if (dMaxX >= dMinX) {
        cw = dMaxX - dMinX + 1;
        ch = dMaxY - dMinY + 1;
        crop = new Float32Array(cw * ch);
        for (let y = 0; y < ch; y++) {
          for (let x = 0; x < cw; x++) crop[y * cw + x] = deskewed[(dMinY + y) * pw2 + (dMinX + x)];
        }
      }
    }

    const scale = 20.0 / Math.max(cw, ch);
    // Thicken very thin strokes before downsampling large images
    if (scale < 0.35) {
      const u8 = new Uint8Array(cw * ch);
      for (let i = 0; i < u8.length; i++) u8[i] = Math.min(255, Math.round(crop[i]));
      const dil = filter1D(u8, cw, ch, 1, true);
      for (let i = 0; i < crop.length; i++) crop[i] = dil[i];
    }

    const newW = Math.max(1, Math.round(cw * scale));
    const newH = Math.max(1, Math.round(ch * scale));
    const resized = resizeBilinear(crop, cw, ch, newW, newH);

    const canvas = new Float32Array(28 * 28);
    const top = Math.floor((28 - newH) / 2);
    const left = Math.floor((28 - newW) / 2);
    for (let y = 0; y < newH; y++) {
      for (let x = 0; x < newW; x++) {
        canvas[(top + y) * 28 + (left + x)] = resized[y * newW + x];
      }
    }

    // Shift center of mass to (13.5, 13.5)
    let mass = 0, mx = 0, my = 0;
    for (let y = 0; y < 28; y++) {
      for (let x = 0; x < 28; x++) {
        const v = canvas[y * 28 + x];
        mass += v;
        mx += x * v;
        my += y * v;
      }
    }
    const shifted = new Float32Array(28 * 28);
    if (mass > 1e-4) {
      const sx = 13.5 - mx / mass;
      const sy = 13.5 - my / mass;
      for (let y = 0; y < 28; y++) {
        for (let x = 0; x < 28; x++) {
          const srcX = x - sx;
          const srcY = y - sy;
          const x0 = Math.floor(srcX), y0 = Math.floor(srcY);
          const fx = srcX - x0, fy = srcY - y0;
          const sample = (yy, xx) => (yy >= 0 && yy < 28 && xx >= 0 && xx < 28 ? canvas[yy * 28 + xx] : 0);
          shifted[y * 28 + x] =
            (sample(y0, x0) * (1 - fx) + sample(y0, x0 + 1) * fx) * (1 - fy) +
            (sample(y0 + 1, x0) * (1 - fx) + sample(y0 + 1, x0 + 1) * fx) * fy;
        }
      }
    }

    let maxVal = 0;
    for (let i = 0; i < shifted.length; i++) if (shifted[i] > maxVal) maxVal = shifted[i];
    const out = new Uint8Array(28 * 28);
    const gain = maxVal > 20 ? 255.0 / maxVal : 1.0;
    for (let i = 0; i < 28 * 28; i++) {
      out[i] = Math.min(255, Math.max(0, Math.round(shifted[i] * gain)));
    }
    return out;
  }

  function mergeVerticalFragments(boxes, medianH) {
    if (boxes.length <= 1) return boxes;
    let merged = boxes.slice().sort((a, b) => a.x - b.x);
    let changed = true;
    while (changed) {
      changed = false;
      const out = [];
      const used = new Array(merged.length).fill(false);
      for (let i = 0; i < merged.length; i++) {
        if (used[i]) continue;
        let { x, y, w, h } = merged[i];
        for (let j = i + 1; j < merged.length; j++) {
          if (used[j]) continue;
          const b = merged[j];
          if (b.x > x + w + 2) break;
          const interW = Math.max(0, Math.min(x + w, b.x + b.w) - Math.max(x, b.x));
          const minW = Math.max(1, Math.min(w, b.w));
          const vGap = Math.max(0, Math.max(y, b.y) - Math.min(y + h, b.y + b.h));
          const isSmall = Math.min(h, b.h) < 0.45 * medianH;
          if (interW / minW >= 0.45 && vGap <= 0.65 * medianH && (isSmall || vGap <= 0.35 * medianH)) {
            const nx0 = Math.min(x, b.x);
            const ny0 = Math.min(y, b.y);
            const nx1 = Math.max(x + w, b.x + b.w);
            const ny1 = Math.max(y + h, b.y + b.h);
            x = nx0; y = ny0; w = nx1 - nx0; h = ny1 - ny0;
            used[j] = true;
            changed = true;
          }
        }
        used[i] = true;
        out.push({ x, y, w, h });
      }
      merged = out.sort((a, b) => a.x - b.x);
    }
    return merged;
  }

  function segmentCharacters(source, deskew = true) {
    const { gray, width: w, height: h } = sourceToGrayscale(source, 800);
    const inv = autoInvertToWhiteOnBlack(gray, w, h);
    const minArea = Math.max(5, Math.floor(w * h * 0.00012));
    const binary = binarizeHandwriting(inv, w, h, minArea);

    const activeRows = [];
    for (let y = 0; y < h; y++) {
      let rowSum = 0;
      for (let x = 0; x < w; x++) if (binary[y * w + x] > 0) rowSum++;
      if (rowSum > 0) activeRows.push(y);
    }
    if (activeRows.length === 0) return { binary, width: w, height: h, chars: [] };

    const rawLines = [];
    let startY = activeRows[0], prevY = activeRows[0];
    for (let i = 1; i < activeRows.length; i++) {
      if (activeRows[i] - prevY > 4) {
        rawLines.push([startY, prevY + 1]);
        startY = activeRows[i];
      }
      prevY = activeRows[i];
    }
    rawLines.push([startY, prevY + 1]);

    const lines = [];
    for (let i = 0; i < rawLines.length; i++) {
      const [y0, y1] = rawLines[i];
      if (y1 - y0 <= 7 && i + 1 < rawLines.length && rawLines[i + 1][0] - y1 <= 14) {
        lines.push([y0, rawLines[i + 1][1]]);
        i++;
      } else {
        lines.push([y0, y1]);
      }
    }

    const chars = [];
    for (let lineIdx = 0; lineIdx < lines.length; lineIdx++) {
      const [ly0, ly1] = lines[lineIdx];
      const lh = ly1 - ly0;
      const lineMask = new Uint8Array(w * lh);
      for (let y = 0; y < lh; y++) {
        for (let x = 0; x < w; x++) lineMask[y * w + x] = binary[(ly0 + y) * w + x] > 0 ? 1 : 0;
      }
      const { boxes, numComp } = labelComponents(lineMask, w, lh);
      if (numComp === 0) continue;

      const rawBoxes = [];
      for (let i = 1; i <= numComp; i++) {
        const b = boxes[i];
        if (b.w * b.h >= 6) rawBoxes.push({ x: b.x, y: ly0 + b.y, w: b.w, h: b.h });
      }
      if (rawBoxes.length === 0) continue;

      const hs = rawBoxes.map((b) => b.h).sort((a, b) => a - b);
      const medianH = Math.max(8, hs[Math.floor(hs.length / 2)]);
      const merged = mergeVerticalFragments(rawBoxes, medianH);

      const ws = merged.map((b) => b.w).sort((a, b) => a - b);
      const medianW = ws[Math.floor(ws.length / 2)];
      const spaceThresh = Math.max(0.45 * medianH, 0.72 * medianW, 8.0);

      for (let idx = 0; idx < merged.length; idx++) {
        const b = merged[idx];
        const padB = 2;
        const cx0 = Math.max(0, b.x - padB);
        const cy0 = Math.max(0, b.y - padB);
        const cx1 = Math.min(w, b.x + b.w + padB);
        const cy1 = Math.min(h, b.y + b.h + padB);
        const pw = cx1 - cx0, ph = cy1 - cy0;
        const crop = new Uint8Array(pw * ph);
        for (let y = 0; y < ph; y++) {
          for (let x = 0; x < pw; x++) {
            const gIdx = (cy0 + y) * w + (cx0 + x);
            crop[y * pw + x] = binary[gIdx] > 0 ? inv[gIdx] : 0;
          }
        }
        const patch28 = normalizeTo28x28(crop, pw, ph, deskew);
        let spaceBefore = false;
        if (idx === 0 && lineIdx > 0) spaceBefore = true;
        else if (idx > 0 && b.x - (merged[idx - 1].x + merged[idx - 1].w) >= spaceThresh) spaceBefore = true;

        chars.push({ patch28, bbox: [b.x, b.y, b.w, b.h], lineIdx, spaceBefore });
      }
    }

    return { binary, width: w, height: h, chars };
  }

  function prepareSingleChar(source, deskew = true) {
    const { gray, width: w, height: h } = sourceToGrayscale(source, 800);
    const border = [];
    for (let x = 0; x < w; x++) border.push(gray[x], gray[(h - 1) * w + x]);
    for (let y = 0; y < h; y++) border.push(gray[y * w], gray[y * w + w - 1]);
    let mean = 0;
    for (let i = 0; i < border.length; i++) mean += border[i];
    mean /= border.length;
    let varSum = 0;
    for (let i = 0; i < border.length; i++) varSum += (border[i] - mean) ** 2;
    const borderStd = Math.sqrt(varSum / border.length);
    let midtones = 0;
    for (let i = 0; i < gray.length; i++) if (gray[i] > 35 && gray[i] < 215) midtones++;

    if (borderStd > 12 || midtones / gray.length > 0.25) {
      const seg = segmentCharacters(source, deskew);
      if (seg.chars.length === 0) return { empty: true, patch28: new Uint8Array(28 * 28) };
      const cxImg = seg.width / 2, cyImg = seg.height / 2;
      const minSide = Math.max(1, Math.min(seg.width, seg.height));
      let best = seg.chars[0], bestScore = -1;
      for (const c of seg.chars) {
        const [x, y, bw, bh] = c.bbox;
        const dist = Math.hypot(x + bw / 2 - cxImg, y + bh / 2 - cyImg);
        const score = (bw * bh) / (1 + dist / minSide);
        if (score > bestScore) { bestScore = score; best = c; }
      }
      return { empty: false, patch28: best.patch28 };
    }

    const inv = autoInvertToWhiteOnBlack(gray, w, h);
    const mask = binarizeHandwriting(inv, w, h, 4);
    let any = false;
    const cleaned = new Uint8Array(w * h);
    for (let i = 0; i < cleaned.length; i++) {
      if (mask[i] > 0) { cleaned[i] = inv[i]; any = true; }
    }
    if (!any) return { empty: true, patch28: new Uint8Array(28 * 28) };
    return { empty: false, patch28: normalizeTo28x28(cleaned, w, h, deskew) };
  }

  function prepareCrnnStrips(source) {
    const { gray, width: w, height: h } = sourceToGrayscale(source, 800);
    const inv = autoInvertToWhiteOnBlack(gray, w, h);
    const binary = binarizeHandwriting(inv, w, h, 4);

    const activeRows = [];
    for (let y = 0; y < h; y++) {
      for (let x = 0; x < w; x++) {
        if (binary[y * w + x] > 0) { activeRows.push(y); break; }
      }
    }
    if (activeRows.length === 0) return [];

    const rawLines = [];
    let yStart = activeRows[0], prevY = activeRows[0];
    for (let i = 1; i < activeRows.length; i++) {
      if (activeRows[i] - prevY > 5) { rawLines.push([yStart, prevY + 1]); yStart = activeRows[i]; }
      prevY = activeRows[i];
    }
    rawLines.push([yStart, prevY + 1]);

    const strips = [];
    for (const [ly0, ly1] of rawLines) {
      const py0 = Math.max(0, ly0 - 2), py1 = Math.min(h, ly1 + 2);
      let minX = w, maxX = -1, minY = py1, maxY = -1;
      for (let y = py0; y < py1; y++) {
        for (let x = 0; x < w; x++) {
          if (binary[y * w + x] > 0) {
            if (x < minX) minX = x;
            if (x > maxX) maxX = x;
            if (y < minY) minY = y;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < minX) continue;

      const cw = maxX - minX + 1, ch = maxY - minY + 1;
      const crop = new Float32Array(cw * ch);
      for (let y = 0; y < ch; y++) {
        for (let x = 0; x < cw; x++) {
          const v = inv[(minY + y) * w + (minX + x)];
          crop[y * cw + x] = v >= 25 ? v : 0;
        }
      }
      const innerH = 28;
      const scale = innerH / Math.max(1, ch);
      const newW = Math.min(624, Math.max(8, Math.round(cw * scale)));
      const resized = resizeBilinear(crop, cw, ch, newW, innerH);
      let maxV = 0;
      for (let i = 0; i < resized.length; i++) if (resized[i] > maxV) maxV = resized[i];
      const gain = maxV > 15 ? 255.0 / maxV : 1.0;

      const leftPad = 6;
      const paddedW = Math.ceil(Math.max(32, leftPad + newW + 6) / 4) * 4;
      const strip01 = new Float32Array(32 * paddedW);
      for (let y = 0; y < innerH; y++) {
        for (let x = 0; x < newW; x++) {
          strip01[(y + 2) * paddedW + (leftPad + x)] = Math.min(1.0, Math.max(0.0, (resized[y * newW + x] * gain) / 255.0));
        }
      }
      strips.push({ strip01, width: paddedW, height: 32 });
    }
    return strips;
  }

  function patchToNormTensor(patch28) {
    const out = new Float32Array(28 * 28);
    for (let i = 0; i < 784; i++) {
      out[i] = (patch28[i] / 255.0 - NORM_MEAN) / NORM_STD;
    }
    return out;
  }

  function stripToNormTensor(strip01) {
    const out = new Float32Array(strip01.length);
    for (let i = 0; i < strip01.length; i++) {
      out[i] = (strip01[i] - NORM_MEAN) / NORM_STD;
    }
    return out;
  }

  function patch28ToDataUrl(patch28) {
    const c = document.createElement('canvas');
    c.width = 28; c.height = 28;
    const cx = c.getContext('2d');
    const img = cx.createImageData(28, 28);
    for (let i = 0; i < 784; i++) {
      const v = patch28[i];
      img.data[i * 4] = v;
      img.data[i * 4 + 1] = v;
      img.data[i * 4 + 2] = v;
      img.data[i * 4 + 3] = 255;
    }
    cx.putImageData(img, 0, 0);
    return c.toDataURL('image/png');
  }

  function segmentedPreviewDataUrl(binary, w, h, chars) {
    const c = document.createElement('canvas');
    let x0 = 0, y0 = 0, x1 = w, y1 = h;
    if (chars.length > 0) {
      const pad = 16;
      x0 = Math.max(0, Math.min(...chars.map((ch) => ch.bbox[0])) - pad);
      y0 = Math.max(0, Math.min(...chars.map((ch) => ch.bbox[1])) - pad);
      x1 = Math.min(w, Math.max(...chars.map((ch) => ch.bbox[0] + ch.bbox[2])) + pad);
      y1 = Math.min(h, Math.max(...chars.map((ch) => ch.bbox[1] + ch.bbox[3])) + pad);
    }
    const cw = Math.max(1, x1 - x0), ch = Math.max(1, y1 - y0);
    c.width = cw; c.height = ch;
    const cx = c.getContext('2d');
    const img = cx.createImageData(cw, ch);
    for (let y = 0; y < ch; y++) {
      for (let x = 0; x < cw; x++) {
        const v = binary[(y0 + y) * w + (x0 + x)];
        const p = (y * cw + x) * 4;
        img.data[p] = v; img.data[p + 1] = v; img.data[p + 2] = v; img.data[p + 3] = 255;
      }
    }
    cx.putImageData(img, 0, 0);
    cx.strokeStyle = '#38bdf8';
    cx.lineWidth = Math.max(2, Math.round(Math.max(cw, ch) / 220));
    for (const item of chars) {
      const [bx, by, bw, bh] = item.bbox;
      cx.strokeRect(bx - x0, by - y0, bw, bh);
    }
    return c.toDataURL('image/png');
  }

  function stripPreviewDataUrl(strips) {
    if (!strips.length) return '';
    const maxW = Math.max(...strips.map((s) => s.width));
    const c = document.createElement('canvas');
    c.width = maxW; c.height = strips.length * 32;
    const cx = c.getContext('2d');
    const img = cx.createImageData(c.width, c.height);
    for (let i = 0; i < img.data.length; i += 4) img.data[i + 3] = 255;
    strips.forEach((s, idx) => {
      const yOff = idx * 32;
      for (let y = 0; y < 32; y++) {
        for (let x = 0; x < s.width; x++) {
          const v = Math.min(255, Math.max(0, Math.round(s.strip01[y * s.width + x] * 255)));
          const p = ((yOff + y) * maxW + x) * 4;
          img.data[p] = v; img.data[p + 1] = v; img.data[p + 2] = v; img.data[p + 3] = 255;
        }
      }
    });
    cx.putImageData(img, 0, 0);
    return c.toDataURL('image/png');
  }

  return {
    segmentCharacters,
    prepareSingleChar,
    prepareCrnnStrips,
    patchToNormTensor,
    stripToNormTensor,
    patch28ToDataUrl,
    segmentedPreviewDataUrl,
    stripPreviewDataUrl,
  };
})();

const canvas = document.getElementById('pad');
const ctx = canvas.getContext('2d');
const brushInput = document.getElementById('brushSize');
const guidesChk = document.getElementById('guidesChk');
const padGuides = document.getElementById('padGuides');
const deskewChk = document.getElementById('deskewChk');
const dropZone = document.getElementById('dropZone');
const statusPill = document.getElementById('statusPill');
const predText = document.getElementById('predText');
const predNote = document.getElementById('predNote');
const detailsArea = document.getElementById('detailsArea');
const previewArea = document.getElementById('previewArea');
const copyBtn = document.getElementById('copyBtn');
const modeTabs = document.querySelectorAll('.mode-tab');
const cameraModal = document.getElementById('cameraModal');
const cameraVideo = document.getElementById('cameraVideo');
const cameraStatus = document.getElementById('cameraStatus');

let currentMode = 'segmented_emnist';
let isDrawing = false;
let lastPoint = null;
let strokesHistory = [];
let uploadedImageEl = null;
let cameraStream = null;
let facingMode = 'environment';

const MODEL_META = {
  models: {
    mnist: {
      file: 'onnx_models/mnist_cnn.onnx',
      labels: ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9'],
    },
    emnist_balanced: {
      file: 'onnx_models/emnist_balanced_cnn.onnx',
      labels: [
        '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
        'A', 'B', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'J',
        'K', 'L', 'M', 'N', 'O', 'P', 'Q', 'R', 'S', 'T',
        'U', 'V', 'W', 'X', 'Y', 'Z', 'a', 'b', 'd', 'e',
        'f', 'g', 'h', 'n', 'q', 'r', 't',
      ],
    },
    crnn_word: {
      file: 'onnx_models/crnn_word.onnx',
      idx_to_char: {
        1: '0', 2: '1', 3: '2', 4: '3', 5: '4', 6: '5', 7: '6', 8: '7', 9: '8', 10: '9',
        11: 'A', 12: 'B', 13: 'C', 14: 'D', 15: 'E', 16: 'F', 17: 'G', 18: 'H', 19: 'I', 20: 'J',
        21: 'K', 22: 'L', 23: 'M', 24: 'N', 25: 'O', 26: 'P', 27: 'Q', 28: 'R', 29: 'S', 30: 'T',
        31: 'U', 32: 'V', 33: 'W', 34: 'X', 35: 'Y', 36: 'Z', 37: 'a', 38: 'b', 39: 'c', 40: 'd',
        41: 'e', 42: 'f', 43: 'g', 44: 'h', 45: 'i', 46: 'j', 47: 'k', 48: 'l', 49: 'm', 50: 'n',
        51: 'o', 52: 'p', 53: 'q', 54: 'r', 55: 's', 56: 't', 57: 'u', 58: 'v', 59: 'w', 60: 'x',
        61: 'y', 62: 'z', 63: ' ',
      },
    },
  },
};

const ortSessions = {};

async function fetchModelBytes(relPath) {
  const fileName = relPath.split('/').pop();
  const candidates = [relPath, fileName, 'web/' + relPath, '../' + relPath];
  const tried = [];
  for (const url of candidates) {
    try {
      const res = await fetch(url);
      if (res.ok) {
        return new Uint8Array(await res.arrayBuffer());
      }
      tried.push(`${url} (HTTP ${res.status})`);
    } catch (e) {
      tried.push(`${url} (${e.message})`);
    }
  }
  throw new Error(`Model file not found. Tried: ${tried.join(', ')}`);
}

async function getSession(modelKey) {
  if (ortSessions[modelKey]) return ortSessions[modelKey];
  if (window.location.protocol === 'file:') {
    throw new Error('Browsers block loading .onnx models from file://. Open via GitHub Pages (https://) or run start_app.bat.');
  }
  if (typeof ort === 'undefined') {
    throw new Error('ONNX Runtime Web failed to load. Check your internet connection.');
  }
  ort.env.wasm.wasmPaths = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
  ort.env.wasm.numThreads = 1;

  const info = MODEL_META.models[modelKey];
  if (!info) throw new Error(`Unknown model: ${modelKey}`);
  statusPill.textContent = 'Loading Model';
  predNote.textContent = 'Loading neural network in browser...';
  const modelBytes = await fetchModelBytes(info.file);
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ['wasm'],
  });
  ortSessions[modelKey] = { session, info };
  return ortSessions[modelKey];
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > maxVal) maxVal = logits[i];
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < exps.length; i++) exps[i] /= sum;
  return exps;
}

function ctcGreedyDecode(logProbs, timeSteps, numClasses, idxToChar) {
  let prevId = 0;
  const chars = [];
  const confs = [];
  let runProbs = [];

  for (let t = 0; t < timeSteps; t++) {
    const off = t * numClasses;
    let bestId = 0;
    let bestLp = logProbs[off];
    for (let c = 1; c < numClasses; c++) {
      if (logProbs[off + c] > bestLp) {
        bestLp = logProbs[off + c];
        bestId = c;
      }
    }
    const prob = Math.exp(bestLp);
    if (bestId === 0) {
      if (prevId !== 0 && runProbs.length > 0) {
        confs.push(runProbs.reduce((a, b) => a + b, 0) / runProbs.length);
        runProbs = [];
      }
      prevId = 0;
      continue;
    }
    if (bestId !== prevId) {
      if (prevId !== 0 && runProbs.length > 0) {
        confs.push(runProbs.reduce((a, b) => a + b, 0) / runProbs.length);
      }
      chars.push(idxToChar[String(bestId)] || '?');
      runProbs = [prob];
    } else {
      runProbs.push(prob);
    }
    prevId = bestId;
  }
  if (prevId !== 0 && runProbs.length > 0) {
    confs.push(runProbs.reduce((a, b) => a + b, 0) / runProbs.length);
  }
  const text = chars.join('').trim();
  const meanConf = confs.length > 0 ? confs.reduce((a, b) => a + b, 0) / confs.length : 0;
  return { text, confidence: meanConf };
}

function setMode(mode) {
  currentMode = mode;
  modeTabs.forEach((tab) => {
    const isActive = tab.getAttribute('data-mode') === mode;
    tab.classList.toggle('active', isActive);
    tab.setAttribute('aria-selected', isActive ? 'true' : 'false');
  });
}

function resetCanvasBackground() {
  ctx.fillStyle = '#ffffff';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}

function saveSnapshot() {
  if (strokesHistory.length > 25) strokesHistory.shift();
  strokesHistory.push(canvas.toDataURL('image/png'));
}

function undoStroke() {
  if (strokesHistory.length <= 1) {
    clearPad();
    return;
  }
  strokesHistory.pop();
  const img = new Image();
  img.onload = () => {
    resetCanvasBackground();
    ctx.drawImage(img, 0, 0);
  };
  img.src = strokesHistory[strokesHistory.length - 1];
}

function clearPad() {
  resetCanvasBackground();
  strokesHistory = [];
  uploadedImageEl = null;
  saveSnapshot();
  predText.textContent = '—';
  predNote.textContent = 'Canvas cleared. Ready for new input.';
  statusPill.textContent = 'Ready';
  detailsArea.innerHTML = '';
  previewArea.innerHTML = '';
}

function getCanvasPoint(evt) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = canvas.width / rect.width;
  const scaleY = canvas.height / rect.height;
  const clientX = evt.touches ? evt.touches[0].clientX : evt.clientX;
  const clientY = evt.touches ? evt.touches[0].clientY : evt.clientY;
  return {
    x: (clientX - rect.left) * scaleX,
    y: (clientY - rect.top) * scaleY,
  };
}

function beginStroke(evt) {
  evt.preventDefault();
  uploadedImageEl = null;
  isDrawing = true;
  lastPoint = getCanvasPoint(evt);
  ctx.strokeStyle = '#0f172a';
  ctx.fillStyle = '#0f172a';
  ctx.lineCap = 'round';
  ctx.lineJoin = 'round';
  ctx.lineWidth = parseInt(brushInput.value, 10);

  ctx.beginPath();
  ctx.arc(lastPoint.x, lastPoint.y, ctx.lineWidth / 2, 0, Math.PI * 2);
  ctx.fill();
}

function continueStroke(evt) {
  if (!isDrawing || !lastPoint) return;
  evt.preventDefault();
  const nextPoint = getCanvasPoint(evt);
  const midX = (lastPoint.x + nextPoint.x) / 2;
  const midY = (lastPoint.y + nextPoint.y) / 2;

  ctx.beginPath();
  ctx.moveTo(lastPoint.x, lastPoint.y);
  ctx.quadraticCurveTo(lastPoint.x, lastPoint.y, midX, midY);
  ctx.lineTo(nextPoint.x, nextPoint.y);
  ctx.stroke();

  lastPoint = nextPoint;
}

function finishStroke() {
  if (!isDrawing) return;
  isDrawing = false;
  lastPoint = null;
  saveSnapshot();
}

function drawImageOntoPad(img) {
  resetCanvasBackground();
  const pad = 20;
  const scale = Math.min(
    (canvas.width - pad * 2) / img.width,
    (canvas.height - pad * 2) / img.height
  );
  const w = img.width * scale;
  const h = img.height * scale;
  ctx.drawImage(img, (canvas.width - w) / 2, (canvas.height - h) / 2, w, h);
  saveSnapshot();
}

function loadImageFile(file) {
  if (!file || !file.type.startsWith('image/')) return;
  const reader = new FileReader();
  reader.onload = () => {
    const img = new Image();
    img.onload = () => {
      uploadedImageEl = img;
      drawImageOntoPad(img);
      runPredict();
    };
    img.src = reader.result;
  };
  reader.readAsDataURL(file);
}

function certaintySummary(score) {
  const pct = Math.round(score * 100);
  if (score >= 0.85) return `${pct}% match — High clarity recognition.`;
  if (score >= 0.6) return `${pct}% match — Clear handwriting detected.`;
  return `${pct}% match — Low contrast or irregular strokes.`;
}

async function runPredict() {
  const mode = currentMode;
  const deskew = deskewChk.checked;
  const source = uploadedImageEl || canvas;

  statusPill.textContent = 'Processing';
  predNote.textContent = 'Analyzing input in browser...';

  try {
    if (mode === 'mnist' || mode === 'emnist_balanced') {
      const prep = InkPreprocess.prepareSingleChar(source, deskew);
      if (prep.empty) {
        statusPill.textContent = 'No Input';
        predText.textContent = '—';
        predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
        detailsArea.innerHTML = '';
        previewArea.innerHTML = '';
        return;
      }

      const { session, info } = await getSession(mode);
      const tensorData = InkPreprocess.patchToNormTensor(prep.patch28);
      const tensor = new ort.Tensor('float32', tensorData, [1, 1, 28, 28]);
      const outputs = await session.run({ input: tensor });
      const probs = softmax(outputs.logits.data);

      const indexed = Array.from(probs, (p, i) => ({ label: info.labels[i], probability: p }));
      indexed.sort((a, b) => b.probability - a.probability);
      const top5 = indexed.slice(0, 5);

      statusPill.textContent = 'Done';
      predText.textContent = top5[0].label;
      predNote.textContent = certaintySummary(top5[0].probability);

      let detailsHtml = '<div class="details-title">Ranked Candidates</div>';
      top5.forEach((item) => {
        const pct = (item.probability * 100).toFixed(1);
        const barWidth = Math.max(4, Math.min(100, Math.round(item.probability * 100)));
        detailsHtml += `
          <div class="guess-row">
            <div class="guess-char">${item.label}</div>
            <div class="guess-track"><div class="guess-fill" style="width:${barWidth}%"></div></div>
            <div class="guess-tag">${pct}%</div>
          </div>`;
      });
      detailsArea.innerHTML = detailsHtml;

      const prevUrl = InkPreprocess.patch28ToDataUrl(prep.patch28);
      previewArea.innerHTML = `
        <div class="details-title">Processed Input Preview</div>
        <img class="preview-img" src="${prevUrl}" alt="Processed preview" />`;
      return;
    }

    if (mode === 'segmented_mnist' || mode === 'segmented_emnist') {
      const baseKey = mode === 'segmented_mnist' ? 'mnist' : 'emnist_balanced';
      const seg = InkPreprocess.segmentCharacters(source, deskew);
      if (seg.chars.length === 0) {
        statusPill.textContent = 'No Input';
        predText.textContent = '—';
        predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
        detailsArea.innerHTML = '';
        previewArea.innerHTML = '';
        return;
      }

      const { session, info } = await getSession(baseKey);
      const n = seg.chars.length;
      const batch = new Float32Array(n * 784);
      for (let i = 0; i < n; i++) {
        batch.set(InkPreprocess.patchToNormTensor(seg.chars[i].patch28), i * 784);
      }
      const tensor = new ort.Tensor('float32', batch, [n, 1, 28, 28]);
      const outputs = await session.run({ input: tensor });
      const logitsAll = outputs.logits.data;
      const numClasses = info.labels.length;

      let textOut = '';
      let prevLine = 0;
      const confs = [];
      const charTiles = [];

      for (let i = 0; i < n; i++) {
        const slice = logitsAll.subarray(i * numClasses, (i + 1) * numClasses);
        const probs = softmax(slice);
        let bestIdx = 0;
        for (let c = 1; c < numClasses; c++) if (probs[c] > probs[bestIdx]) bestIdx = c;
        const ch = info.labels[bestIdx];
        const conf = probs[bestIdx];

        if (i > 0 && seg.chars[i].lineIdx > prevLine) textOut += '\n';
        else if (seg.chars[i].spaceBefore) textOut += ' ';
        textOut += ch;
        prevLine = seg.chars[i].lineIdx;
        confs.push(conf);

        charTiles.push({
          char: ch,
          confidence: conf,
          patchUrl: InkPreprocess.patch28ToDataUrl(seg.chars[i].patch28),
        });
      }

      const meanConf = confs.reduce((a, b) => a + b, 0) / confs.length;
      statusPill.textContent = 'Done';
      predText.textContent = textOut || '""';
      predNote.textContent = certaintySummary(meanConf);

      let detailsHtml = `<div class="details-title">Segmented Characters (${charTiles.length})</div><div class="tiles-grid">`;
      for (const tile of charTiles) {
        detailsHtml += `
          <div class="tile-card">
            <img src="${tile.patchUrl}" alt="${tile.char}" />
            <div class="tile-char">${tile.char}</div>
            <div class="tile-score">${Math.round(tile.confidence * 100)}%</div>
          </div>`;
      }
      detailsHtml += '</div>';
      detailsArea.innerHTML = detailsHtml;

      const prevUrl = InkPreprocess.segmentedPreviewDataUrl(seg.binary, seg.width, seg.height, seg.chars);
      previewArea.innerHTML = `
        <div class="details-title">Processed Input Preview</div>
        <img class="preview-img" src="${prevUrl}" alt="Processed preview" />`;
      return;
    }

    // CRNN Words & Sentences mode
    const strips = InkPreprocess.prepareCrnnStrips(source);
    if (strips.length === 0) {
      statusPill.textContent = 'No Input';
      predText.textContent = '—';
      predNote.textContent = 'No handwriting detected. Draw on the canvas or upload an image.';
      detailsArea.innerHTML = '';
      previewArea.innerHTML = '';
      return;
    }

    const { session, info } = await getSession('crnn_word');
    const lineTexts = [];
    const lineConfs = [];

    for (const s of strips) {
      const norm = InkPreprocess.stripToNormTensor(s.strip01);
      const tensor = new ort.Tensor('float32', norm, [1, 1, 32, s.width]);
      const outputs = await session.run({ input: tensor });
      const [tSteps, , numClasses] = outputs.log_probs.dims;
      const decoded = ctcGreedyDecode(outputs.log_probs.data, tSteps, numClasses, info.idx_to_char);
      lineTexts.push(decoded.text);
      lineConfs.push(decoded.confidence);
    }

    const meanConf = lineConfs.reduce((a, b) => a + b, 0) / lineConfs.length;
    statusPill.textContent = 'Done';
    predText.textContent = lineTexts.join('\n') || '""';
    predNote.textContent = certaintySummary(meanConf);
    detailsArea.innerHTML = '';

    const prevUrl = InkPreprocess.stripPreviewDataUrl(strips);
    previewArea.innerHTML = `
      <div class="details-title">Processed Input Preview</div>
      <img class="preview-img" src="${prevUrl}" alt="Processed preview" />`;
  } catch (err) {
    statusPill.textContent = 'Error';
    predNote.textContent = err.message || 'Browser inference failed.';
  }
}

// Event Listeners
resetCanvasBackground();
saveSnapshot();

modeTabs.forEach((tab) => {
  tab.addEventListener('click', () => setMode(tab.getAttribute('data-mode')));
});

canvas.addEventListener('mousedown', beginStroke);
canvas.addEventListener('mousemove', continueStroke);
window.addEventListener('mouseup', finishStroke);

canvas.addEventListener('touchstart', beginStroke, { passive: false });
canvas.addEventListener('touchmove', continueStroke, { passive: false });
window.addEventListener('touchend', finishStroke);

document.getElementById('readBtn').addEventListener('click', runPredict);
document.getElementById('undoBtn').addEventListener('click', undoStroke);
document.getElementById('clearBtn').addEventListener('click', clearPad);

copyBtn.addEventListener('click', () => {
  const txt = predText.textContent.trim();
  if (!txt || txt === '—') return;
  navigator.clipboard?.writeText(txt);
  copyBtn.textContent = 'Copied!';
  setTimeout(() => { copyBtn.textContent = 'Copy'; }, 1200);
});

guidesChk.addEventListener('change', () => {
  padGuides.classList.toggle('hidden', !guidesChk.checked);
});

document.getElementById('fileInput').addEventListener('change', (evt) => {
  loadImageFile(evt.target.files[0]);
});

dropZone.addEventListener('dragover', (evt) => {
  evt.preventDefault();
  dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => {
  dropZone.classList.remove('drag-over');
});
dropZone.addEventListener('drop', (evt) => {
  evt.preventDefault();
  dropZone.classList.remove('drag-over');
  if (evt.dataTransfer.files && evt.dataTransfer.files[0]) {
    loadImageFile(evt.dataTransfer.files[0]);
  }
});

// Live Camera Support
function stopCameraStream() {
  if (cameraStream) {
    cameraStream.getTracks().forEach((track) => track.stop());
    cameraStream = null;
  }
  cameraVideo.srcObject = null;
}

async function openCameraModal() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    predNote.textContent = 'Camera is not supported in this browser — try Upload Image instead.';
    return;
  }
  cameraModal.classList.remove('hidden');
  cameraStatus.textContent = 'Starting camera...';
  stopCameraStream();
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({
      video: { facingMode, width: { ideal: 1280 }, height: { ideal: 720 } },
      audio: false,
    });
    cameraVideo.srcObject = cameraStream;
    cameraStatus.textContent = 'Camera active — position handwriting inside the frame.';
  } catch (err) {
    cameraStatus.textContent = 'Could not access camera. Please allow camera permission and try again.';
  }
}

function closeCameraModal() {
  stopCameraStream();
  cameraModal.classList.add('hidden');
}

function captureCameraFrame() {
  if (!cameraStream || !cameraVideo.videoWidth) {
    cameraStatus.textContent = 'Camera is still warming up...';
    return;
  }
  const vw = cameraVideo.videoWidth;
  const vh = cameraVideo.videoHeight;
  const sx = Math.round(vw * 0.10);
  const sy = Math.round(vh * 0.14);
  const sw = Math.round(vw * 0.80);
  const sh = Math.round(vh * 0.72);

  const snap = document.createElement('canvas');
  snap.width = sw;
  snap.height = sh;
  snap.getContext('2d').drawImage(cameraVideo, sx, sy, sw, sh, 0, 0, sw, sh);

  const img = new Image();
  img.onload = () => {
    uploadedImageEl = img;
    drawImageOntoPad(img);
    closeCameraModal();
    runPredict();
  };
  img.src = snap.toDataURL('image/png');
}

document.getElementById('cameraBtn').addEventListener('click', openCameraModal);
document.getElementById('closeCameraBtn').addEventListener('click', closeCameraModal);
document.getElementById('captureBtn').addEventListener('click', captureCameraFrame);
document.getElementById('flipCameraBtn').addEventListener('click', () => {
  facingMode = facingMode === 'environment' ? 'user' : 'environment';
  openCameraModal();
});
cameraModal.addEventListener('click', (evt) => {
  if (evt.target === cameraModal) closeCameraModal();
});
window.addEventListener('keydown', (evt) => {
  if (evt.key === 'Escape' && !cameraModal.classList.contains('hidden')) {
    closeCameraModal();
  }
});

