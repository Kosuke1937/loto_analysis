"""ミニロト4個一致の条件付き再現。Python 3.10以上、標準ライブラリのみ。
実行: python replay_1407_1409.py
過去の10口から復元した分類順 SCHEDULE を与える。将来の分類順を決める処理は未復元。
各分類内で直前300回の3数字共起合計が高い順、同点は辞書順。数字4回、ペア2回、3数字組1回まで。
Codexでの次の課題は、SCHEDULEを過去情報だけで生成する関数の独立検証。
PORTFOLIOSは照合専用。2回の成績を未知回の予測精度として扱わない。
"""
from itertools import combinations
from collections import Counter

"""Mini Loto main-number-only record, draws 500–1410.
Source: Kosuke1937/loto_analysis, data/miniloto-chunk-3.js through chunk-8.js.
Encoding 0-9,A-V = the integer 0..31; five chars per draw.
Do not use bonus numbers; draw order is consecutive.
"""
PACK_500_699 = '''JKNPSCDGHL235DEBILNR8AOSV5GJKM4EFNOAJQRS369EP2DMTUIJLNUDGQSV8EPTU3BIJPFGLPU5LOPQ3CEFQCQSTUBGIKR29PTV23BEU49EPQ4JMNR8HIJO7AHMO1ELPR45GLVBDFNP2BEFL57EGK235GJDLMQR5ALRS6DJNV7MPQUIKNOVEIKMO9ARTU8ADKL9INQT2JMRT19AGN39BKR47HMP39ITU1FNST38JMT5NPTV56GNTACJOP8GMSV12AOV7BEHS2DNOU26NOS1FIOT46GHO8ILMS4AGMU247BGBDHTU156GP27CFH45IJU9HJMTIJKST38NSUACKOP8CGOUAHNQS1256A9MRST16INTFLMNT378DFAGKLR68ALN5ALOP5BGJU14FHN14EFQ26CEU3EMOU13ABG69BEMEJNOV156AFBHJTU4BIQV3ADMQ47BHJ489DJ56NPQBEMST25AMU7BFKN69AER2DGHJ4FLQU37ABT1234MAEFGO3EIMP45QSU2BDMP56DJS9KNUV78CIUDJLPT3ELQU38EHUCILPUBIORU2GHKS7GNPU4CDJK7ILRS39GJSACEMV47EKU2ELPV6CIOUDEKPR49EFQ57BCOJKNQVBCEHQ6AEFK12AHK13GQT34GJV3FIKP6EFPQ2CJKU6EORVCDGKT8DLQU15AFL1GIRU6EKTV6FISV5BEHM9MQRV9BHJM5DFKR8DIJO36GUV367AL6DIJL3BIJL4BIOQ8BFKV25JSTBGKMU6BMPR79CEI4AFMN9EINU78BFQ59MUV7CFUV269JK79FSV19ALV69BGT7CHKSABHOT89JQV79GRT478PV46QRT7EJMR38KMS6CLOP123OP6LRSV46IMSAGNOUFHLOP5BNTV23BFO6CHJU48KPR17FNQACDJP8BJLU357AI29HOT459FQCDJNPBGMNP39AKP9DENV5HLOP5CFGK4JKRS59FJU57HPR235EO6CLOS'''
PACK_700_899 = '''689LQ48DFQACDKN3AGSV2BLOP8GILM46FGT2BNRTABKST25GHI2FIPQ35AHP37IRV4DMSV6AKMV2359MDIJKO35ENQ2BGJO29IMR5BHJK35CFM46HLU479PV7EHMT6BQSU12GIP47EGO19BDSDGHKT357EM79ISU46GTV59BIK68ACD3EGNU2EHKR5CIJN7BENT14JOV24JPS6BCFP35GQV4FIKU245EO3ADEM2AFIK1CNTU267BF1BEGU259DJ7FIJUBNQRV2AKNOBCOPUKLMPR589RUCFLPR8EJMO8INOU17EPU7EGLV238AT35CEI127ABGJKMV58CGS68APV23NOR3BFMOCIJMU7BMQUBEFLR126BQ569KU56EOV6EFIV4AKMOADEQU189ADDFGIK27ALO479EL45AFKEJLPT7LMQS56LSTBFMQV1LSTU45BGVBDFJL6GIUVCDFIM6AIKV348AV26BEI3AJLU89TUV38ANR12HJQ1JKMP57KMP59LTV24IJR789CT89BHU3BLNS57DHJ89QRU28BDP6CFGV89ADL2GHMP369EF23CPVKLQRS157EI1ANRT59EGI29EFO8CKLV68ILN78AHS6AEIN4GMST38CLQ18LNR346NV28BFQ8CJNV56KNT79HJL9AFJV69FOS5DLPQ19BNT5FKST459OP46BCF26ERU15BFV567DI9IKOP2ENSU3BEMQ3AMOU1HRUV7IJLV23MTV4EHJK12DFIAJKOV29FIM6BHIU3GMNV27HMO1AFOT24LOS6EFPQDHJSV89LUV48CHR379DN12BRSEIQSU38GHV4GIQSDNOSU19EPU2EGJU3CMNV4HORVFGOSU46ANT678MO238BSIJKLR5EKMN238ST2DORV57BCLABHTU278IU1HILP7AMRV9HLOR1BKNT34JST6HOTV56CHM17COVAHTUV23CJLBEKMPBGLNU789BEBDGHQGHINV57KOP17JKV'''
PACK_900_1110 = '''1FIMP2ADNO68GMS25LOT358HL4HIMR2467N34AMVIJLNV3CEKRAEKQU234DG9CJLM29HLN27FJOEMOQRHINSU19AORGKMRT479FN5FMOP68AEU2DELM8KLMR278EN9EJRU39IRT167HI49BJN245BK9EOPR23IOP13EHJ34MQT378BD3BDKV7LNPV5CDFO49GLM8CKNS49PRS3BCFS27AMT4BISU5BDGREHLPV5EOST37JOR36CDM1256L58CES39CQR4AFGI459MTBGLNP9CHLU6FIMT2FQTV3AFHJ239EJ235GK2BIKT3AFIP47HLSGJRSU7DFJS1BPQR47BEV15AKO14IOR24JRS7HIKODJLMR17CDVAILORAIJST24FGJ9HLMN18KQS1ANPS8ORUVABJSU58KMR6ACFN245GR5BGHQ1LMPR6DFHL19BEL27AGU39HNP139FU1EHKV14OTU78JRV15ELU9JKMQ138BE17JKP6HIKT38EIQ5CGMR29BKRBEFMT1IMRU5DIQVAFJNQ2ABPV34MQR28HNRAHKLU9GLUV1DIQT16BJS4HJKP356KP5LNPR9GLNODGNRT56GNO3CHOUDJNPT5DORT2CMNQ4BCNS34DJN3EFMQ56HLR238GR349BTLOQRS58HLN19ELQ2CEOVCMRST38BGV7EGNS7JNOR25LNU4JMOU7ADPR39EFRBCJNS79NOPCJRSU357AIGNOST8CJPQ18BJN2GLQV2FJNS7BCLM489EQ23DGN2JPQV15IJL3CELP9DLNQ2GJOR2BDGIJNOSV5AJNSEINTVAIKQR158ST8BEGVFHKMN2ADFS23KOV139EP79BRV234RV34ACD2DLOUFIKMR4BDGV57BMQ3HJPV3AGHP26EGQ45DJL234OP12EJT13JQTBJSTV9AGHS2IJSU1349G28EHQ3DIJM4CFMP1EPTV9DEJM2CHNU358EM4AGLO12CKM5CIJO3DHSV135ENDIJPR18ACT8DKQT167LV7GKNS4BGLQ2ILPU7AGIT6AEHJ7FHQR27JNS'''

def get_history():
    import contextlib, io, sys
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    with contextlib.redirect_stdout(io.StringIO()):
        import audit_miniloto_1411 as a
    pack=PACK_500_699 + PACK_700_899 + PACK_900_1110 + a.encoded
    assert len(PACK_500_699)==1000, len(PACK_500_699)
    assert len(PACK_700_899)==1000,len(PACK_700_899)
    assert len(PACK_900_1110)==1055,len(PACK_900_1110)
    assert len(pack)==(1410-500+1)*5,len(pack)
    chars='0123456789ABCDEFGHIJKLMNOPQRSTUV'
    H={n:[chars.index(c) for c in pack[5*(n-500):5*(n-499)]] for n in range(500,1411)}
    assert H[1395]==[20,25,26,27,31]
    assert H[1407]==[7,13,15,26,28]
    assert H[1409]==[14,21,22,30,31]
    assert H[1410]==[17,18,26,28,30]
    return H

if __name__=='__main__':
    h=get_history();print(len(h),h[500],h[1000],h[1407],h[1409],h[1410])

# (coarse Flow, band) cell sequence observed in the archived pre-draw purchase proposals.
SCHEDULE={
 1407:[('1-3-0','1-3-1-0'),('1-3-0','1-2-2-0'),('1-3-1','1-2-1-1'),('0-4-0','1-2-2-0'),('1-2-0','2-1-1-1'),('1-3-0','3-1-1-0'),('1-3-0','0-2-2-1'),('1-3-0','1-4-0-0'),('1-3-0','0-1-4-0'),('2-1-1','0-1-2-2')],
 1409:[('1-3-0','2-0-3-0'),('0-4-0','1-2-2-0'),('1-4-0','2-1-2-0'),('2-3-0','3-0-2-0'),('1-2-1','2-1-1-1'),('0-3-1','2-2-1-0'),('1-3-1','1-1-3-0'),('0-4-1','2-1-1-1'),('1-2-2','2-1-1-1'),('0-2-2','0-1-2-2')]
}

def model(H,draw,cells,metric='Triple',ban_three_run=False):
    past_300=[H[d] for d in range(draw-300,draw)]
    p=Counter(s for r in past_300 for s in combinations(r,2))
    tri=Counter(s for r in past_300 for s in combinations(r,3))
    prev=set(H[draw-1]);prev_pm1={n+q for n in prev for q in (-1,1)}
    prev2_pm1={n+q for n in H[draw-2] for q in (-1,0,1)}
    prev35=set(n for k in range(3,6) for n in H[draw-k])
    cat={n:'A' if n in prev else 'B' if n in prev_pm1 else 'C' if n in prev2_pm1 else 'D' if n in prev35 else 'O' for n in range(1,32)}
    def state(a):
        c=Counter(cat[n] for n in a)
        b=[0,0,0,0]
        for n in a:b[0 if n<=9 else 1 if n<=19 else 2 if n<=29 else 3]+=1
        return f"{c['A']}-{c['B']+c['C']}-{c['D']}",'-'.join(map(str,b))
    def score(a):
        pr=sum(p[z] for z in combinations(a,2));t=sum(tri[z] for z in combinations(a,3))
        return t if metric=='Triple' else pr+5*t if metric=='P5T' else pr
    groups={k:[] for k in set(cells)}
    for a in combinations(range(1,32),5):
        st=state(a)
        if st in groups:groups[st].append((score(a),a))
    for st in groups:groups[st].sort(key=lambda v:(-v[0],v[1]))
    selected=[]
    num=Counter();pc=Counter();tc=Counter()
    for k in cells:
        chosen=None
        for s,a in groups[k]:
            if ban_three_run and any(a[i]+1==a[i+1] and a[i]+2==a[i+2] for i in range(3)):continue
            if any(num[n]>=4 for n in a):continue
            if any(pc[pr]>=2 for pr in combinations(a,2)):continue
            if any(tc[tr]>=1 for tr in combinations(a,3)):continue
            chosen=a;break
        if chosen is None:
            selected.append(None)
            continue
        selected.append(list(chosen))
        num.update(chosen);pc.update(combinations(chosen,2));tc.update(combinations(chosen,3))
    return selected


PORTFOLIOS={
 1407:[
  [4,13,14,16,21],[5,11,16,22,29],[1,16,17,23,31],[7,13,15,28,29],
  [5,7,10,21,31],[4,6,7,11,28],[12,17,22,28,31],[7,11,12,13,17],
  [17,21,27,28,29],[19,21,29,30,31]],
 1409:[
  [6,8,21,27,29],[1,12,16,22,23],[1,5,12,27,29],[2,3,7,25,28],
  [3,6,14,20,31],[1,3,11,16,20],[7,17,26,28,29],[3,4,16,27,31],
  [4,5,11,29,30],[14,21,27,30,31]],
}

if __name__ == "__main__":
    history = get_history()
    for draw, cells in SCHEDULE.items():
        past = {k: v for k, v in history.items() if k < draw}
        generated = model(past, draw, cells)
        reference = PORTFOLIOS[draw]
        winner = set(history[draw])
        exact = [i for i, (a,b) in enumerate(zip(generated,reference),1) if a == b]
        print(draw, "再現した口番号", exact, "本数字", sorted(winner))
        for i, (a,b) in enumerate(zip(generated,reference),1):
            print(i, "再生成", a, "一致数", len(winner.intersection(a or [])),
                  "保存候補", b, "一致数", len(winner.intersection(b)))
        assert len(exact) == {1407: 1, 1409: 10}[draw]
        assert len(winner.intersection(reference[{1407: 3, 1409: 9}[draw]])) == 4
