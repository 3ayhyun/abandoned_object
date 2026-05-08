import time
import math
import numpy as np
from enum import Enum
from scipy.optimize import linear_sum_assignment

class objectState(Enum):
    UNASSIGNED = -1
    WITH_OWNER = 0
    SEPARATED = 1
    SUSPECTED = 2
    LOST = 3

class abandonedObject:
    def __init__(self, config):
        
        self.config = config
        self.fps = config.get('fps', 30)

        self.dist_threshold = config.get('dist_threshold', 0.05) # distance 정규화된 좌표를 기준으로 설정해야한다 
        self.suspect_threshold_min = config.get('suspect_threshold_min', 15) # minute : separated로부터 15분 
        self.lost_threshold_min = config.get('lost_threshold_min', 15) # minute : suspected로부터 15분
        self.unassigned_threshold_min = config.get('unassigned_threshold_min', 5)

        self.clean_threshold_sec = config.get('clean_threshold_sec', 3) # second : last_seen - current frame 가 일정 second를 지나면 딕셔너리에서 삭제 
        self.prev_clean_threshold_sec = config.get('prev_clean_threshold', 1) # second : last_seen - current frame이 일정 second를 지나면 prev_bbox, prev_last_seen에서 삭제

        self.static_dist_threshold = config.get('static_dist_threshold', 0.01)
        self.iou_threshold = config.get('iou_threshold', 0.9)

        # 프레임으로 계산하여 처리하는 것이 time함수를 사용하는것보다 안정적
        self.unassigned_threshold = self.unassigned_threshold_min * 60 * self.fps
        self.suspect_threshold = self.suspect_threshold_min * 60 * self.fps
        self.lost_threshold = self.lost_threshold_min * 60 * self.fps
        self.clean_threshold = self.clean_threshold_sec * self.fps
        self.prev_clean_threshold = self.prev_clean_threshold_sec * self.fps

        self.score_threshold = config.get('score_threshold', 0.7)
        self.restore_threshold = config.get('restore_threshold', 0.7)

        # owner score 가중치
        self.w_vector = config.get('w_vector', 0.4)
        self.w_dist   = config.get('w_dist',   0.6)

        # stay_score 기준 프레임 (이 프레임 이상 머물면 stay_score = 1.0)
        self.stay_target_frames = config.get('stay_target_frames', 150)

        # static_start 리셋 기준 stay_score (미달 시 지나가는 사람으로 간주)
        self.stay_reset_threshold = config.get('stay_reset_threshold', 0.5)

        # MISSING 유예 시간 (프레임): score 미달 후 이 시간 안에 복구 안 되면 SUSPECTED
        self.missing_threshold_sec = config.get('missing_threshold_sec', 10)
        self.missing_threshold = self.missing_threshold_sec * self.fps

        # stay_frames: obj_id → {person_bbox_hash → frames}
        # person ID 무관하게 bbox 위치 기반으로 체류 시간 누적
        self.stay_frames = {}

        # 이동벡터를 구하기 위해 이전 bbox를 저장하는 딕셔너리
        self.prev_bbox = {}
        self.prev_last_seen = {}

        # state가 바뀔때마다 다른 딕셔너리로 옮기는 작업보다 간단히 상태만 수정하면 되므로 하나의 딕셔너리로 관리
        self.obj_state = {}

        # 누군가 분실물을 가져갔을때 시점, object id를 저장하는 딕셔너리
        self.picked_up = {}

    def update(self, frame_id, tracks):
        '''
            매프레임마다 tracking되는 object들의 상태를 업데이트해나간다 
        
            1. owner_check로 person_id와 object들의 주인 관계를 묶음
            2. person과 object가 멀어지는 것을 감지하여 state를 업데이트해나감 

            state : SEPARATED -> SUSPECTED -> LOST

            objs_state 저장형태 : object_id{
                            'class' : 물체의 종류(detector에서 분류한 class)
                            'owner_id' : ?,
                            'state' : 0(with_owenr) 1(separated), 2(suspected), 3(lost)
                            'bbox' : ?, bbox는 seaprated된 순간 갱신한다 -> 가만히 있는 물체의 id스위치가 일어나도 id를 복구하기 위해
                            'ReID_saved' : True/False,
                            'last_seen' : ?,
                            'separated_start' : ?
                            'suspected_start' : ?,
                            'lost_start' : ?,
                            'static_start' : ?,
                            'restart_with_owner' : ? 누군가 다시 가져갈 수 있으므로 시작점 기록}
                - state = 2인경우 class(object의 종류)와 color(추후 색구분/추출하는 방법을 찾는경우 추가) 정보도 추가 

            objs_owner 저장형태 : owner_id{'object_ids' : [id1 ,id2, ...]}
            
            이후 owner의 ReID를 저장하고싶은 경우 
            { owner_id{'object_ids' :[id1, id2,...],
                     'ReID_list' : [상태벡터1, 상태벡터2, ...]} }형태로 확장
    
                                   obj id는 set 형태로 저장 => 중복 방지

            ReId 외형정보 상태백터는 object와 떨어지는 순간 추출하여 저장한다
            여러 물건을 잃어버릴 수 있으므로 잃어버릴때마다 저장하여 누적
            이후 찾으러왔을때 ReID매칭시 ReID_list안의 상태벡터들의 cosine similarity를 구하여 max값을 이용
            -> 잃어버린 역순으로 찾으러오지 않고 다른물건 먼저 찾으러 오는 경우때문에 이렇게 이용
            
            즉 
            if objects_state의 object_id['ReID_saved'] == False and object_id['state'] == 0 
                외형정보를 추출
                objects_owner의 owner_id['ReID_list'].append()를 통해 저장
                object_id['ReID_saved'] = True로 변경


            + SEPARATED 시작 프레임, SUSPECTED 시작 프레임, LOST 시작 프레임을 저장하는 것이 중요해보임 
            
        '''
        #1. tracks에서 person, object 분리 
        # 저장형태 : {id1 : track, id2 : track, ...}
        person = {}
        obj = {}
        for track in tracks:
            track_id, cls = track[4], track[5]
            if cls == 'person':
                person[track_id] = track
            else:
                obj[track_id] = track

        # 2. restore id 
        # _restore_id를 초반에 실행함으로 보정된 id의 객체의 상태 갱신을 수행할 수 있게한다 
        obj = self._restore_objId(obj)

        # 3. restore가 반영된 new track results를 생성
        new_track_results = list(person.values()) + list(obj.values())

        # 4. 매 프레임 임시 owner 갱신
        self._update_temp_owner(frame_id, new_track_results)

        # 5. 임시 owner 기반 WITH_OWNER 상태갱신
        # 수정: SEPARATED 전이 제거 → owner 사라지면 UNASSIGNED로 복귀 (매 프레임 임시 owner 갱신 방식으로 변경)
        # 수정: SEPARATED → SUSPECTED → LOST 전이 로직 제거, 분실 판정은 is_static 기반으로만 처리
        for obj_id, obj_track in obj.items():
            if obj_id not in self.obj_state:
                continue

            owner_id = self.obj_state[obj_id].get('owner_id')
            owner = person[owner_id] if owner_id in person else None
            distance = calc_distance(obj_track[:4], owner[:4] if owner is not None else None)

            curr_state = self.obj_state[obj_id]['state']

            if distance <= self.dist_threshold:
                self._set_state(frame_id, obj_id, objectState.WITH_OWNER)
                self.obj_state[obj_id]['bbox'] = None
                self.obj_state[obj_id]['missing_start'] = None
            elif curr_state == objectState.WITH_OWNER:
                # owner 없음: MISSING 타이머로 유예 기간 부여 (일시적 ID 스위치 흡수)
                missing_start = self.obj_state[obj_id].get('missing_start')
                if missing_start is None:
                    self.obj_state[obj_id]['missing_start'] = frame_id
                elif frame_id - missing_start >= self.missing_threshold:
                    # 유예 기간 초과 → UNASSIGNED로 복귀
                    self._set_state(frame_id, obj_id, objectState.UNASSIGNED)
                    self.obj_state[obj_id]['bbox'] = obj_track[:4]
                    self.obj_state[obj_id]['missing_start'] = None

        # 6. is_static 기반 UNASSIGNED → SUSPECTED → LOST 전이
        for obj_id, obj_track in obj.items():
            if obj_id not in self.obj_state:
                continue

            state = self.obj_state[obj_id].get('state')

            # SUSPECTED, LOST 상태일 때 매 프레임 bbox 갱신 (restore_id를 위해)
            if state in (objectState.SUSPECTED, objectState.LOST):
                self.obj_state[obj_id]['bbox'] = obj_track[:4]

            # SUSPECTED → LOST
            if state == objectState.SUSPECTED:
                if self._turn_lost(obj_id, frame_id):
                    self._set_state(frame_id, obj_id, objectState.LOST)
                continue

            if state != objectState.UNASSIGNED:
                continue

            curr_bbox = obj_track[:4]
            prev_bbox = self.prev_bbox.get(obj_id)

            is_static = self._is_static(curr_bbox, prev_bbox)
            if not is_static:
                self.obj_state[obj_id]['static_start'] = None
                self.obj_state[obj_id]['alone_start'] = None
                continue

            # static_start: 순수하게 물체 정지 시점
            if self.obj_state[obj_id]['static_start'] is None:
                self.obj_state[obj_id]['static_start'] = frame_id

            # alone_start: 정지 + 실제 주인 없음 시점
            owner_id = self.obj_state[obj_id].get('owner_id')
            if owner_id is not None:
                stay_score = self._calc_stayScore(obj_id, owner_id)
                if stay_score >= self.stay_reset_threshold:
                    self.obj_state[obj_id]['alone_start'] = None
                    continue

            if self.obj_state[obj_id]['alone_start'] is None:
                self.obj_state[obj_id]['alone_start'] = frame_id

            lapse = frame_id - self.obj_state[obj_id]['alone_start']

            # UNASSIGNED → SUSPECTED
            if lapse >= self.unassigned_threshold:
                self._set_state(frame_id, obj_id, objectState.SUSPECTED)
                self.obj_state[obj_id]['bbox'] = curr_bbox
                
        
        # 7. 모든 object의 last seen frame 갱신 
        for obj_id in obj:
            if obj_id in self.obj_state:
                self.obj_state[obj_id]['last_seen'] = frame_id

        # 8. prev_bbox, prev_last_seen 업데이트
        for track in new_track_results:
            track_id = track[4]
            self.prev_bbox[track_id] = track[:4]
            self.prev_last_seen[track_id] = frame_id
        
        # 9. 저장공간 정리 
        self._clean(frame_id)

        # 10. new track results에 state 정보 추가 -> 화면 출력시 suspected: orange / lost: red 
        results = []
        for track in new_track_results:
            track_id = track[4]
            state = self.obj_state[track_id].get('state') if track_id in self.obj_state else None
            results.append(list(track) + [state.name if state else None])

        ## 작동 확인용 출력
        #for obj_id, obj in self.obj_state.items():
          #  print(obj_id, ' : ',  obj)

        return results
    
    def _update_temp_owner(self, frame_id, track_results):
        '''
            매 프레임 각 object에 대해 score가 가장 높은 person을 임시 owner로 갱신
            score = (1 - distance/dist_threshold) + 이동벡터의 cosine similarity
            score_threshold 미달 or 주변에 person 없으면 owner_id = None
        '''
        persons = []
        objects = []
        for track in track_results:
            cls = track[5]
            if cls == 'person':
                persons.append(track)
            else:
                objects.append(track)

        for obj in objects:
            obj_id = obj[4]
            obj_cls = obj[5]
            obj_bbox = obj[0:4]

            # obj_state에 없으면 초기화
            if obj_id not in self.obj_state:
                self.obj_state[obj_id] = {
                    'class': obj_cls,
                    'owner_id': None,
                    'state': objectState.UNASSIGNED,
                    'bbox': None,
                    'last_seen': frame_id,
                    'separated_start': None,
                    'suspected_start': None,
                    'lost_start': None,
                    'static_start': None,
                    'alone_start': None,
                    'missing_start': None,
                }

            self.prev_bbox.setdefault(obj_id, None)

            max_score = float('-inf')
            best_person_id = None

            for person in persons:
                person_id = person[4]
                self.prev_bbox.setdefault(person_id, None)

                person_bbox = person[0:4]
                distance = calc_distance(obj_bbox, person_bbox)

                if distance > self.dist_threshold:
                    continue

                # object가 person bbox 위로 완전히 벗어나면 제외
                if obj_bbox[3] < person_bbox[1]:
                    continue

                # stay_frames 누적 (person_id 기반, 근처에 있었던 누적 프레임 수)
                self.stay_frames.setdefault(obj_id, {})
                self.stay_frames[obj_id][person_id] = self.stay_frames[obj_id].get(person_id, 0) + 1

                owner_score = self._calc_ownerScore(obj_id, person_id, obj_bbox, person_bbox)

                if owner_score > max_score:
                    max_score = owner_score
                    best_person_id = person_id

            # score_threshold 이상이면 임시 owner 갱신, 아니면 None
            if best_person_id is not None and max_score >= self.score_threshold:
                self.obj_state[obj_id]['owner_id'] = best_person_id
            else:
                self.obj_state[obj_id]['owner_id'] = None

    def _restore_objId(self, obj):
        '''
            obj => 현재 frame에서 추적된 대상
            obj : {id1 : track, id2 : track, ...}

            SEPARATED, SUSPECTED, LOST상태에서의 object는 대부분 이동하지 않은 고정된 상태일 것이다 
            이를 이용하여 prev bbox(object_state['bbox'])와 curr_bbox의 iou를 비교하여 id를 복구한다 
            -> score = (w1 x iou) + (w2 x distance) / (w1 + w2)를 이용하여 복구하는 방향으로 수정 
            복구된 id와 기존 track을 담은 new track results를 return
            tracker의 output results 형태와 동일한 형태로 new track results를 만들어야한다 
            저장형태: [[float(x1 / img_w),
                     float(y1 / img_h),
                     float(x2 / img_w),
                     float(y2 / img_h),
                     int(strack.track_id),
                     int(strack.class_id)], ...] =>  tlbr 형태의 bbox
        '''
        # 현재 id와 복구된 id를 매핑 || {curr_id : restore_id}
        restore_id_map = {}
        # iou 와 distance 가중치
        w_iou, w_dist = 0.7, 0.3
        # math.exp의 k값
        k = 2
        
        curr_ids = [
            curr_id for curr_id in obj.keys()
            if curr_id not in self.obj_state or
              self.obj_state[curr_id]['state'] is not objectState.WITH_OWNER
        ]

        '''1. 복구 대상 수집'''
        restore_ids = []
        restore_bboxes = []
        for obj_id, obj_info in self.obj_state.items():
            state = obj_info['state']

            if state == objectState.WITH_OWNER:
                continue
            
            if obj_id in obj: # obj(현재 프레임에서 tracking중인 objects)안에 있으면 id switch가 일어난게 아니므로
                continue
            
            # WITH_OWNER가 아니면 bbox를 업데이트하니 상관없지만 혹시모르는 상황을 대비하여 작성
            prev_bbox = obj_info['bbox']
            if prev_bbox is None:
                continue

            # 위의 if문들에 걸러지지 않았다면 id switch가 일어난 것이라고 판단한다 
            restore_ids.append(obj_id)
            restore_bboxes.append(prev_bbox)

        '''2. cost matrix 생성'''
        if restore_ids and curr_ids: # 복구대상이 없거나 첫프레임인경우... 에는 불필 계산할 필요 없음
            cost_matrix = np.zeros((len(restore_ids), len(curr_ids)))

            for i, prev_bbox in enumerate(restore_bboxes):
                for j, curr_id in enumerate(curr_ids):
                    track = obj[curr_id]
                    curr_bbox = track[:4]

                    iou = calc_iou(prev_bbox, curr_bbox)
                    distance = calc_distance(prev_bbox, curr_bbox)
                    dist_score = math.exp(k * -distance)

                    score = ((w_iou * iou) + (w_dist * dist_score)) / (w_iou + w_dist)

                    cost_matrix[i][j] = 1 - score
        
            '''3. hungarian matching'''
            row_ind, col_ind = linear_sum_assignment(cost_matrix)

            for row, col in zip(row_ind, col_ind):
                score = 1 - cost_matrix[row][col]
            
                if score >= self.restore_threshold:
                    curr_id = curr_ids[col]
                    restore_id = restore_ids[row]

                    restore_id_map[curr_id] = restore_id

        ''' 4. new_obj 생성 : restore된 id를 반영 '''
        new_obj = {}
        for curr_id, track in obj.items():
            new_track = list(track)
            restored_id = restore_id_map.get(curr_id, curr_id) # restore_id_map에 curr_id와 매핑된 복구할 id가 없다면 현재 curr_id를 restored_id로한다

            # key값이 중복되지않게 해뒀지만 혹시모를 상황을 대비해 같은 key가 2개일때 덮어씌기 방지
            if restored_id in new_obj:
                restored_id = curr_id

            new_track[4] = restored_id
            new_obj[restored_id] = new_track

        return new_obj

    def _abandObject_disappeared(self, obj_id, frame_id):
        '''
            SUSPECTED/LOST 상태에서 object가 사라진 경우
            누군가 가져간 것으로 간주하고 picked_up에 기록
            조건 미충족(UNASSIGNED/WITH_OWNER)이면 반환
        '''
        obj_info = self.obj_state.get(obj_id)
        if obj_info is None:
            return

        state = obj_info.get('state')
        if state not in (objectState.SUSPECTED, objectState.LOST):
            return

        self.picked_up[obj_id] = {
            'frame_id': frame_id,
            'class': obj_info['class'],
            'last_state': state.name,
            'last_seen': obj_info['last_seen'],
        }

    def _clean(self, frame_id):
        '''딕셔너리에 무한히 저장할 수 없으므로 정리해줘야한다 
            1. last seen frame 과 현재 frame을 비교하여 일정 프레임이 지나면 삭제 
                - obj_owner : obj_id를 삭제
                - objs_owners : owner_id 안의 [obj1, 2, 3..] obj들이 모두 사라지면 owner_id를 삭제
                - obj_state : obj_id 삭제 
                - prev_bbox : obj_id 삭제, person_id도 삭제해야한다 => self.prev_last_seen을 따로 만들어 일정 프레임이 지나면 삭제하는 것이 좋아보인다 

            삭제 기준
            obj_state : max_missing_frame(5초)
            pair_hist : owner_check에서 주종관계가 정해지면 삭제됨 but 주종관계가 끝까지 정해지지않으면 삭제되지 않음 
                        새로운 삭제 기준 추가해야함 
                        owner후보는 주종관계가 정해지기 전 id switch가 일어나면 새로운 id 기준으로 다시 owner check하면 되므로 owner가 사라지면 삭제해도 무방할것 같음
                        -> owner_check에서 삭제하도록 하면 됨
            obj_owner : object가 일정 frame이 지나도록 나타나지 않으면 삭제
            objs_owner : owner_id의 스위치가일어나면 어차피 그 owner은 끝까지 없는 상태이므로 object들이 모두 사라지면 삭제
                         어떤 object가 obj_owner에서 삭제되면
                         그 object를 objs_owner[owner_id]에서도 제거
                         그리고 그 owner가 가진 object가 하나도 없으면 owner_id 삭제

        obj_state의 object를 기준으로 한다 => obj_state를 돌면서 last_seen과 현재 frame의 차이를 계산하는 방식 
        '''
        # 1. obj_state기준 object 삭제
        # 1-1 삭제할 조건을 만족하는 id를 수집
        delete_obj_ids = []
        for obj_id, obj_info in self.obj_state.items():
            last_seen = obj_info.get('last_seen') 

            if last_seen is None:
                continue

            lapse = frame_id - last_seen
            if lapse >= self.clean_threshold:
                delete_obj_ids.append(obj_id)

        # 1-2 delete_obj_ids의 obj_id를 각 저장공간에서 삭제
        for obj_id in delete_obj_ids:
            self._abandObject_disappeared(obj_id, frame_id)
            self.obj_state.pop(obj_id, None)
            self.prev_bbox.pop(obj_id, None)
            self.prev_last_seen.pop(obj_id, None)
            self.stay_frames.pop(obj_id, None)
            # 제거: obj_owner, pair_hist, objs_owner 정리 - owner 확정 방식 제거로 불필요
        
        # 2. prev_bbox 정리
        # 2-1 삭제할 조건을 만족하는 id 수집
        delete_prev_ids = []
        for track_id, last_seen in self.prev_last_seen.items():

            if last_seen is None:
                continue

            lapse = frame_id - last_seen

            if lapse >= self.prev_clean_threshold:
                delete_prev_ids.append(track_id)
        
        for track_id in delete_prev_ids:
            self.prev_bbox.pop(track_id, None)
            self.prev_last_seen.pop(track_id, None)


    def _set_state(self, frame_id, obj_id, new_state):
        '''
            state update
        '''
        if new_state == objectState.WITH_OWNER:
            self.obj_state[obj_id]['separated_start'] = None
            self.obj_state[obj_id]['suspected_start'] = None
            self.obj_state[obj_id]['lost_start'] = None
            self.obj_state[obj_id]['state'] = new_state
            #self.obj_state[obj_id]['bbox'] = None
            return 

        elif new_state == objectState.SEPARATED:
            if self.obj_state[obj_id]['state'] != objectState.SEPARATED: # start frame id는 처음 한번만 업데이트해야한다 매번 업데이트하면 안됨 
                self.obj_state[obj_id]['separated_start'] = frame_id

        elif new_state == objectState.SUSPECTED:
            if self.obj_state[obj_id]['state'] != objectState.SUSPECTED:
                self.obj_state[obj_id]['suspected_start'] = frame_id

        elif new_state == objectState.LOST:
            if self.obj_state[obj_id]['state'] != objectState.LOST:
                self.obj_state[obj_id]['lost_start'] = frame_id
        # state 갱신
        self.obj_state[obj_id]['state'] = new_state
        #self.obj_state[obj_id]['bbox'] = obj_bbox


    def _calc_ownerScore(self, obj_id, person_id, obj_bbox, person_bbox):
        '''
            owner_score = w_dist * dist_score + w_vector * vector_sim
        '''
        distance = calc_distance(obj_bbox, person_bbox)
        dist_score = 1 - distance / self.dist_threshold

        prev_obj = self.prev_bbox.get(obj_id)
        prev_person = self.prev_bbox.get(person_id)
        if prev_obj is None or prev_person is None:
            return self.w_dist * dist_score

        obj_mv = calc_motionVector(obj_bbox, prev_obj)
        person_mv = calc_motionVector(person_bbox, prev_person)
        vector_sim = calc_cosineSim(obj_mv, person_mv)

        return self.w_dist * dist_score + self.w_vector * vector_sim
    
    def _turn_suspected(self, obj_id, frame_id):
        '''
            separated start frame과 현재 framge을 비교, suspect threshold 이상이면 flag = true
        '''
        if frame_id - self.obj_state[obj_id]['separated_start'] >= self.suspect_threshold:
            return True
        else:
            return False

    def _turn_lost(self, obj_id, frame_id):
        '''
            suspected start frame과 현재 frame을 비교, suspect threshold 이상이면 flag = true
        '''
        if frame_id - self.obj_state[obj_id]['suspected_start'] >= self.lost_threshold:
            return True
        else:
            return False
        
    def _is_static(self, curr_bbox, prev_bbox):
        '''
            curr_bbox가 prev_bbox와 비교했을때 고정된 상태로 볼 수 있는가를 판단
            두 박스의 iou, distance를 구하여 각 threshold를 통해 판단
        '''
        if curr_bbox is None or prev_bbox is None:
            return False

        iou = calc_iou(curr_bbox, prev_bbox)
        distance = calc_distance(curr_bbox, prev_bbox)
        
        if iou >= self.iou_threshold and distance <= self.static_dist_threshold:
            return True
        
        return False


'''
    아래 코드들은 추후 utils.py로 분리
'''
  
def calc_center(bbox):
    '''
        center x, y를 구하는 함수 
        tlbr 형태의 bbox의 center좌표를 구한다 
    '''
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    return (cx, cy)

def calc_distance(obj_bbox, person_bbox):
    '''
        ojcect와 person 사이의 거리를 구한다 
        1. object와 person의 중심좌표의 거리로 구한다 -> 변수가 많아보임 
        2. object의 중심좌표와 person에서 가장 변동이 적은 안정적인 bottom의 중심좌표로 구하다 
        3. 최단거리를 각 변의 중심좌표와의 거리중 최단 거리를 선택한다 
        4. cctv에서 가장 잘 보이는 머리부분의 중심좌표 이용 ***
        현재 1을 사용
    '''
    if obj_bbox is None or person_bbox is None:
        return np.inf
    obj_cx, obj_cy = calc_center(obj_bbox)
    p_cx, p_cy = calc_center(person_bbox)

    distance = math.dist([obj_cx, obj_cy], [p_cx, p_cy])

    return distance
    
    
def calc_motionVector(curr_bbox, prev_bbox):
    ''' 
        이동벡터 계산 
        : 현재 obj_id의 bbox, person_id의 bbox와 prev_bbox에 있는 이전 프레임 bbox를 이용하여 계산 

        return 값: obj의 이동벡터, person의 이동벡터 
    '''
    curr_center = calc_center(curr_bbox)
    prev_center = calc_center(prev_bbox)

    mv = [curr_center[0] - prev_center[0], curr_center[1] - prev_center[1]]

    return mv
    
def calc_cosineSim(obj_mv, person_mv):
    '''
        obj motiob vector와 person motion vector를 이용하여 cosine simillarity를 계산 

        obj person 둘중 하나가 정지상태로 인해 norm이 0인 경우 0/0이 되므로 NaN이 나온다 
        예외로 이 경우 0을 return 
    '''
    norm_obj, norm_person = np.linalg.norm(obj_mv), np.linalg.norm(person_mv)
    if norm_obj == 0 or norm_person == 0:
        return 0
    
    return np.dot(obj_mv, person_mv) / (norm_obj * norm_person)

def calc_stayScore(self, obj_id, person_id):
    stay_count = self.stay_frames.get(obj_id, {}).get(person_id, 0)
        
    return min(1.0, stay_count / self.stay_target_frames)

def calc_iou(bbox1, bbox2):
    '''
        curr_bbox : 현재 프레임 object의 bbox
        obj_bbox : state가 SEPARATED, SUSPECTED, LOST인  object의 bbox

        iou를 계산하여 return
    '''
    # 교집합 좌표
    x1 = max(bbox1[0], bbox2[0])
    y1 = max(bbox1[1], bbox2[1])
    x2 = min(bbox1[2], bbox2[2])
    y2 = min(bbox1[3], bbox2[3])

    # 교집합 area
    w = max(0, (x2 - x1))
    h = max(0, (y2 - y1))
    inter_area = w * h

    # 합집합 : curr_bbox_area + obj_bbox_area - inter_area
    bbox1_area = (bbox1[2] - bbox1[0]) * (bbox1[3] - bbox1[1])
    bbox2_area = (bbox2[2] - bbox2[0]) * (bbox2[3] - bbox2[1])
    union_area = bbox1_area + bbox2_area - inter_area

    # 겹치는 부분이 없으면 0
    if union_area <= 0:
        return 0
    
    # iou
    iou = inter_area / union_area
    return iou
    
'''view_w = 1280
view_h = 720
def _to_pixel(bbox_norm):
    x1 = int(bbox_norm[0] * view_w)
    y1 = int(bbox_norm[1] * view_h)
    x2 = int(bbox_norm[2] * view_w)
    y2 = int(bbox_norm[3] * view_h)
            
    x1 = max(0, min(x1, view_w))
    y1 = max(0, min(y1, view_h))
    x2 = max(0, min(x2, view_w))
    y2 = max(0, min(y2, view_h))

    return x1, y1, x2, y2'''

'''def calc_shortest_distance(self, object_bbox, person_bbox):

        distance = 

        return distance'''
