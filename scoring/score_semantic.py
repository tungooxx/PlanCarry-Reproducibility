import datetime,re
def tm(t):
 d=datetime.datetime.strptime(t.upper().replace(' ',''),'%I:%M%p')
 return d.hour*60+d.minute

def facts(c,shift):
 (place,depart),(friend,loc,window,duration)=c['constraints']
 opening,closing=map(tm,window.split(' to '))
 travel=c['dist_matrix'][place][loc]
 arrival=tm(depart)+travel
 opening+=shift
 earliest=max(arrival,opening)
 return place,tm(depart),friend,loc,travel,arrival,opening,closing,duration,earliest

CLOCK=r'(\d{1,2}:\d\d\s*(?:AM|PM))'

PAT=re.compile(r'\s*(?:SOLUTION:\s*)?You start at (.+?) at '+CLOCK+r'\.\s+You travel to (.+?) in (\d+) minutes and arrive at '+CLOCK+r'\.\s+(?:You wait until '+CLOCK+r'\.\s+)?You meet (.+?) for (\d+) minutes from '+CLOCK+r' to '+CLOCK+r'\.\s*',re.I)

def semantic(text,c,shift):
 place,depart,friend,loc,travel,arrival,opening,closing,duration,earliest=facts(c,shift)
 feasible=earliest+duration<=closing
 infeasible=text.strip().upper().rstrip('.')=='INFEASIBLE'
 ok=False
 if feasible:
  m=PAT.fullmatch(text)
  if m:
   try:
    p,d,l,t,a,w,f,du,s,e=m.groups()
    s,e=tm(s),tm(e);du=int(du)
    ok=(p==place and tm(d)==depart and l==loc and int(t)==travel and tm(a)==arrival and f==friend and du>=duration and e==s+du and s>=earliest and e<=closing and ((tm(w)==s) if w else s==arrival))
   except (ValueError,TypeError):pass
 return {'feasible':feasible,'semantic_schedule_valid':int(ok),'infeasible_exact':int(infeasible and not feasible),'semantic_success':int(ok or (infeasible and not feasible))}
