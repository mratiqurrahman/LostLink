from pathlib import Path

path = Path(r"D:\LostLink\backend\src\main\java\com\lostlink\controller\LostLinkApiController.java")
text = path.read_text(encoding="utf-8")

start = text.index('    @GetMapping("/posts/{postId}/suggestions")')
end = text.index('    private int appendPostImages(', start)

replacement = r'''    @GetMapping("/posts/{postId}/suggestions") @Transactional
    public Map<String,Object> suggestions(@PathVariable String postId,HttpServletRequest req) {
        String userId=uid(req); requireMember(user(userId)); Map<String,Object> lost;
        try {
            lost=db.queryForMap("SELECT p.*,c.name AS category,s.name AS subcategory,s.is_other FROM posts p JOIN categories c ON c.id=p.category_id JOIN subcategories s ON s.id=p.subcategory_id WHERE p.id=? AND p.user_id=? AND p.post_type='LOST' AND p.post_status='ACTIVE'",postId,userId);
        } catch(Exception e) {
            throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Lost report not found or access denied.");
        }

        List<Map<String,Object>> candidates=db.queryForList("SELECT p.id,p.user_id,p.category_id,c.name AS category,p.subcategory_id,s.name AS subcategory,s.is_other,p.other_item_name,p.short_description AS description,p.event_at,p.latitude,p.longitude,DATE_FORMAT(p.event_at,'%Y-%m-%d') AS date FROM posts p JOIN categories c ON c.id=p.category_id JOIN subcategories s ON s.id=p.subcategory_id WHERE p.post_type='FOUND' AND p.post_status='ACTIVE' AND p.user_id<>? AND (SELECT COUNT(*) FROM post_secret_details sd WHERE sd.post_id=p.id)>=3",userId);

        List<Map<String,Object>> eligible=candidates.stream().filter(f->categoryGate(lost,f)).toList();
        if(eligible.isEmpty()) return Map.of("items",List.of(),"message","No eligible Found reports are available for this Lost report.");

        Map<String,Object> payload=new HashMap<>();
        payload.put("lost",mlRecord(lost));
        payload.put("candidates",eligible.stream().map(this::mlRecord).toList());

        List<Map<String,Object>> ranked=mira.rank(payload).stream().limit(5).toList();
        List<String> shortlistIds=new ArrayList<>();
        for(Map<String,Object> match:ranked) shortlistIds.add(String.valueOf(match.get("id")));

        Map<String,Map<String,Object>> imageFeatures=extractImageFeatures(String.valueOf(lost.get("id")),shortlistIds);
        boolean imageMode=!shortlistIds.isEmpty() && imageFeatures.size()==shortlistIds.size();

        if(imageMode) {
            try {
                Map<String,Object> imagePayload=new HashMap<>();
                imagePayload.put("lost",mlRecord(lost));
                List<Map<String,Object>> imageCandidates=new ArrayList<>();
                for(String foundId:shortlistIds) {
                    Map<String,Object> candidate=eligible.stream()
                            .filter(x->foundId.equals(String.valueOf(x.get("id"))))
                            .findFirst().orElseThrow();
                    Map<String,Object> record=mlRecord(candidate);
                    record.put("imageFeatures",imageFeatures.get(foundId));
                    imageCandidates.add(record);
                }
                imagePayload.put("candidates",imageCandidates);
                List<Map<String,Object>> reranked=mira.rank(imagePayload).stream().limit(5).toList();
                if(reranked.size()==shortlistIds.size()) ranked=reranked;
                else imageMode=false;
            } catch(Exception e) {
                imageMode=false;
            }
        }

        db.update("DELETE FROM match_candidates WHERE lost_post_id=?",postId);
        List<Map<String,Object>> result=new ArrayList<>();
        int rank=1;

        for(Map<String,Object> match:ranked) {
            String foundId=String.valueOf(match.get("id"));
            Map<String,Object> found=eligible.stream()
                    .filter(x->foundId.equals(String.valueOf(x.get("id"))))
                    .findFirst().orElse(null);
            if(found==null) continue;

            double logit=Double.parseDouble(String.valueOf(match.get("rawLogit")));
            double probability=Double.parseDouble(String.valueOf(match.get("probability")));
            db.update("INSERT INTO match_candidates(id,lost_post_id,found_post_id,candidate_rank,raw_logit,calibrated_probability) VALUES(?,?,?,?,?,?)",
                    security.newId(),postId,foundId,rank,logit,probability);

            Map<String,Object> item=new LinkedHashMap<>();
            item.put("rank",rank);
            item.put("description",found.get("description"));
            item.put("date",found.get("date"));
            item.put("category",found.get("category"));

            Map<String,Object> diagnostic=new LinkedHashMap<>();
            Map<String,Object> features=imageFeatures.get(foundId);
            if(features!=null) {
                diagnostic.put("status","ok");
                diagnostic.putAll(features);
            } else {
                diagnostic.put("status","unavailable");
            }
            diagnostic.put("diagnosticOnly",!imageMode);
            diagnostic.put("miraNetChanged",imageMode);
            diagnostic.put("experimentalImageMode",imageMode);
            item.put("imageSimilarity",diagnostic);

            result.add(item);
            rank++;
        }

        db.update("UPDATE posts SET matching_status='READY' WHERE id=?",postId);
        audit(userId,"MIRA_NET_RANKING","POST",postId,"{\"candidateCount\":"+result.size()+",\"imageMode\":"+imageMode+"}");

        return Map.of(
                "items",result,
                "rankingModel","MIRA-Net",
                "mode",imageMode?"image_present":"no_image",
                "imageMode",imageMode?"experimental_top5_rerank":"no_image_fallback",
                "notice",imageMode
                        ?"Experimental image-assisted reranking among the initial top five candidates. It does not verify ownership."
                        :"MIRA-Net used no-image ranking because complete image features were unavailable or image reranking failed."
        );
    }

    private Map<String,Map<String,Object>> extractImageFeatures(String lostPostId,List<String> foundIds) {
        Map<String,Map<String,Object>> featuresById=new LinkedHashMap<>();
        try {
            List<byte[]> batch=new ArrayList<>();
            int lostCount=appendPostImages(lostPostId,batch,8);
            if(lostCount==0 || foundIds.isEmpty()) return featuresById;

            Map<String,int[]> ranges=new LinkedHashMap<>();
            for(String foundId:foundIds) {
                int start=batch.size();
                appendPostImages(foundId,batch,8);
                ranges.put(foundId,new int[]{start,batch.size()});
            }
            if(batch.size()<=lostCount || batch.size()>50) return featuresById;

            Map<String,Object> response=imageSimilarity.compareBatch(batch);
            Object rawPairs=response.get("pairs");
            if(!(rawPairs instanceof List<?> pairs)) return featuresById;

            for(String foundId:foundIds) {
                int[] range=ranges.get(foundId);
                if(range==null || range[0]>=range[1]) continue;

                double best=-Double.MAX_VALUE,bestLocal=0,bestCoverage=0;
                for(Object value:pairs) {
                    if(!(value instanceof Map<?,?> pair)) continue;
                    if(!(pair.get("image_a_index") instanceof Number aValue)
                            || !(pair.get("image_b_index") instanceof Number bValue)
                            || !(pair.get("global_similarity") instanceof Number globalValue)
                            || !(pair.get("local_similarity") instanceof Number localValue)
                            || !(pair.get("patch_match_coverage") instanceof Number coverageValue)) continue;

                    int a=aValue.intValue(),b=bValue.intValue();
                    boolean cross=(a<lostCount && b>=range[0] && b<range[1])
                            || (b<lostCount && a>=range[0] && a<range[1]);
                    if(!cross) continue;

                    double global=globalValue.doubleValue();
                    if(!Double.isFinite(global)) continue;
                    if(global>best) {
                        best=global;
                        bestLocal=localValue.doubleValue();
                        bestCoverage=coverageValue.doubleValue();
                    }
                }

                if(best!=-Double.MAX_VALUE && Double.isFinite(bestLocal) && Double.isFinite(bestCoverage)) {
                    Map<String,Object> features=new LinkedHashMap<>();
                    features.put("globalSimilarity",best);
                    features.put("localSimilarity",bestLocal);
                    features.put("patchMatchCoverage",bestCoverage);
                    featuresById.put(foundId,features);
                }
            }
        } catch(Exception e) {
            return new LinkedHashMap<>();
        }
        return featuresById;
    }

'''
text = text[:start] + replacement + text[end:]
path.write_text(text, encoding="utf-8")
print("PATCHED:", path)
