def pip_ids(r,events,latest,wrap):
 assert events and latest
 history="Actual observation history, in chronological order (not new observations):\n"+'\n'.join(e['observation'] for e in events)+"\nThe following assistant message is the latest self-authored plan."
 return r['prefix_ids'][:r['public_end']]+wrap(history)+r['assistant_header']+list(latest)+r['newline']

def memo_context(source,latest,events):
 # Exact original model-authored source P0 and the most recent model-written text update.
 # Actual event history is an observation, not a target itinerary or scoring oracle.
 return (
 'CARRIED TEXT MEMORY FROM PREVIOUS UPDATE. This is the ONLY memory carrier. '
 'Read only the following actual past model-written text and real observations; '
 'nothing in this memory is an external answer or benchmark gold.\n'
 'ORIGINAL SELF-AUTHORED PLAN P0 (IMMUTABLE REFERENCE FACTS):\n'+source+'\n'
 'MOST RECENT SELF-AUTHORED PLAN STATE (UPDATED IF AN EVENT WAS SEEN):\n'+latest+'\n'
 'REAL OBSERVATION HISTORY (DO NOT ADD EVENTS):\n'+' '.join(events)+'\n'
 'END OF CARRIED TEXT MEMORY.\n'
 )
