"""장면별 모델 출력 캐시 (main/cache/<모듈>/<영상>_<설정>.pkl).
모델 계산 결과만 저장하고 판정 규칙은 매번 그대로 돌리므로, 같은 영상·같은 모델·같은 설정이면 결과가 같다.
모델이나 설정이 바뀌면 파일 이름(설정 문자열)이 달라져 새로 계산한다."""
import copy
import os
import pickle

import paths


class CacheMiss(RuntimeError):
    """--cache-only 로 돌렸는데 캐시에 없는 장면 → 영상으로 한 번 돌려 캐시를 채워야 함"""


class FrameCache:
    STRICT = False          # run_video --cache-only: 캐시에 없는 장면이면 계산하지 않고 멈춤 (영상이 없으므로)

    def __init__(self, module, name, setting, every=60):
        self.module = module
        self.file = paths.MAIN / "cache" / module / f"{name}_{setting}.pkl" if name else None
        self.store, self.every, self.miss = {}, every, 0
        if self.file and self.file.exists():
            self.store = pickle.load(open(self.file, "rb"))
            print(f"[{module}] 캐시 {len(self.store)}장 사용: {self.file.name}")
        self._saved = len(self.store)

    def get(self, t, compute):
        k = round(t, 3)
        if k not in self.store:
            if FrameCache.STRICT:
                raise CacheMiss(f"[{self.module}] 캐시에 없는 장면 {k}초 ({self.file.name if self.file else '캐시 없음'})")
            self.miss += 1
            self.store[k] = copy.deepcopy(compute())
            if self.file and len(self.store) - self._saved >= self.every:
                self.save()
        return copy.deepcopy(self.store[k])               # 판정 코드가 값을 고쳐도 캐시는 그대로

    def save(self):
        if not self.file or len(self.store) == self._saved:
            return
        self.file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.file.with_suffix(".tmp")
        pickle.dump(self.store, open(tmp, "wb"))
        os.replace(tmp, self.file)
        self._saved = len(self.store)
