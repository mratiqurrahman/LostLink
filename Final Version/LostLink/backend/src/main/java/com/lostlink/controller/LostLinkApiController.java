package com.lostlink.controller;

import com.lostlink.service.ImageStorageService;
import com.lostlink.service.IsnetClientService;
import com.lostlink.service.ImageSimilarityClientService;
import com.lostlink.service.MiraClientService;
import com.lostlink.service.SecurityService;
import jakarta.servlet.http.HttpServletRequest;
import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.http.*;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.transaction.annotation.Transactional;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;
import org.springframework.web.server.ResponseStatusException;

import java.io.IOException;
import java.nio.file.Files;
import java.security.MessageDigest;
import java.sql.Timestamp;
import java.time.LocalDateTime;
import java.util.*;

@RestController
@RequestMapping("/api/v1")
public class LostLinkApiController {
    private final JdbcTemplate db;
    private final SecurityService security;
    private final ImageStorageService images;
    private final IsnetClientService isnet;
    private final MiraClientService mira;
    private final ImageSimilarityClientService imageSimilarity;

    public LostLinkApiController(JdbcTemplate db, SecurityService security, ImageStorageService images, IsnetClientService isnet, MiraClientService mira, ImageSimilarityClientService imageSimilarity) {
        this.db=db; this.security=security; this.images=images; this.isnet=isnet; this.mira=mira;
        this.imageSimilarity=imageSimilarity;
    }

    private String uid(HttpServletRequest req) { return security.requireUserId(req.getHeader(HttpHeaders.AUTHORIZATION)); }
    private Map<String,Object> user(String id) {
        try { return db.queryForMap("SELECT id,full_name,email,phone,account_role,account_status FROM users WHERE id=?",id); }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.UNAUTHORIZED,"Account not found."); }
    }
    private void active(Map<String,Object> u) { if(!"ACTIVE".equals(String.valueOf(u.get("account_status")))) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"This account is suspended."); }
    private void requireMember(Map<String,Object> u) { active(u); if(!"USER".equals(role(u))) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"A regular User account is required."); }
    private String role(Map<String,Object> u) { return String.valueOf(u.get("account_role")); }
    private boolean admin(Map<String,Object> u) { return "ADMIN".equals(role(u)); }
    private boolean staff(Map<String,Object> u) { return admin(u) || "MODERATOR".equals(role(u)); }
    private void requireStaff(Map<String,Object> u) { active(u); if(!staff(u)) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Staff access is required."); }
    private void requireAdmin(Map<String,Object> u) { active(u); if(!admin(u)) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Administrator access is required."); }
    private String s(Map<String,Object> m,String k) { Object v=m.get(k); return v==null?null:String.valueOf(v); }
    private long n(Map<String,Object> m,String k) { Object v=m.get(k); if(v==null) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Missing field: "+k); return Long.parseLong(String.valueOf(v)); }
    private boolean truth(Object v) { return v instanceof Boolean b?b:v instanceof Number n&&n.intValue()!=0; }
    private String eventTime(String value) { try { return Timestamp.valueOf(LocalDateTime.parse(value)).toString(); } catch(Exception e) { throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Choose a valid event date and time."); } }
    private Double coordinate(Object v,double max,String label) {
        if(v==null || String.valueOf(v).isBlank()) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Select a location on the map.");
        try { double d=Double.parseDouble(String.valueOf(v)); if(!Double.isFinite(d)||Math.abs(d)>max) throw new Exception(); return d; }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"The selected map location is invalid."); }
    }
    private Map<String,Object> publicUser(Map<String,Object> u) {
        Map<String,Object> x=new LinkedHashMap<>(); x.put("id",u.get("id")); x.put("fullName",u.get("full_name")); x.put("email",u.get("email")); x.put("phone",u.get("phone"));
        x.put("role",u.get("account_role")); x.put("accountStatus",u.get("account_status")); return x;
    }
    private void audit(String actor,String type,String entity,String entityId,String metadata) {
        db.update("INSERT INTO audit_events(id,actor_user_id,event_type,entity_type,entity_id,event_metadata) VALUES(?,?,?,?,?,?)",security.newId(),actor,type,entity,entityId,metadata);
    }

    @GetMapping("/health")
    public Map<String,Object> health() {
        try { db.queryForObject("SELECT 1",Integer.class); return Map.of("status","ok","database","up","miraNetReady",mira.isHealthy(),"model","MIRA-Net","mode","no_image"); }
        catch(Exception e) { return Map.of("status","degraded","database","down","miraNetReady",false,"model","MIRA-Net"); }
    }

    @PostMapping("/auth/register") @Transactional
    public Map<String,Object> register(@RequestBody Map<String,Object> body) {
        String name=Objects.toString(body.get("fullName"),"").strip(), email=Objects.toString(body.get("email"),"").strip().toLowerCase(Locale.ROOT), password=Objects.toString(body.get("password"),"");
        if(name.length()<2||name.length()>120||!email.matches("^[^\\s@]+@[^\\s@]+\\.[^\\s@]+$")||password.isEmpty()||password.length()>128) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Use a valid name/email and a password between 1 and 128 characters.");
        if(db.queryForObject("SELECT COUNT(*) FROM users WHERE email=?",Integer.class,email)>0) throw new ResponseStatusException(HttpStatus.CONFLICT,"An account with this email already exists.");
        String id=security.newId(); db.update("INSERT INTO users(id,full_name,email,phone,password_hash,account_role) VALUES(?,?,?,?,?,'USER')",id,name,email,s(body,"phone"),security.hashPassword(password));
        Map<String,Object> u=user(id); return Map.of("token",security.issueToken(id,"USER"),"user",publicUser(u));
    }
    @PostMapping("/auth/login")
    public Map<String,Object> login(@RequestBody Map<String,Object> body,HttpServletRequest req) { return authenticate(body,"USER",req); }
    @PostMapping("/auth/admin-login")
    public Map<String,Object> adminLogin(@RequestBody Map<String,Object> body,HttpServletRequest req) { return authenticate(body,"ADMIN",req); }
    @PostMapping("/auth/moderator-login")
    public Map<String,Object> moderatorLogin(@RequestBody Map<String,Object> body,HttpServletRequest req) { return authenticate(body,"MODERATOR",req); }
    private Map<String,Object> authenticate(Map<String,Object> body,String requiredRole,HttpServletRequest req) {
        String email=Objects.toString(body.get("email"),"").strip().toLowerCase(Locale.ROOT), password=Objects.toString(body.get("password"),"");
        String ip=req.getRemoteAddr()==null?"unknown":req.getRemoteAddr();
        db.update("DELETE FROM auth_login_attempts WHERE attempted_at<DATE_SUB(CURRENT_TIMESTAMP,INTERVAL 1 DAY)");
        int recent=db.queryForObject("SELECT COUNT(*) FROM auth_login_attempts WHERE email=? AND ip_address=? AND succeeded=0 AND attempted_at>=DATE_SUB(CURRENT_TIMESTAMP,INTERVAL 15 MINUTE)",Integer.class,email,ip);
        if(recent>=5) throw new ResponseStatusException(HttpStatus.TOO_MANY_REQUESTS,"Too many sign-in attempts. Try again in 15 minutes.");
        List<Map<String,Object>> rows=db.queryForList("SELECT * FROM users WHERE email=?",email);
        boolean valid=!rows.isEmpty() && security.verifyPassword(password,String.valueOf(rows.get(0).get("password_hash")));
        String foundRole=valid?String.valueOf(rows.get(0).get("account_role")):"";
        valid=valid && requiredRole.equals(foundRole);
        db.update("INSERT INTO auth_login_attempts(email,ip_address,succeeded) VALUES(?,?,?)",email,ip,valid);
        if(!valid) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED,switch(requiredRole){case "ADMIN"->"Admin email or password is incorrect.";case "MODERATOR"->"Moderator email or password is incorrect.";default->"User email or password is incorrect.";});
        Map<String,Object> u=rows.get(0); if(!"ACTIVE".equals(String.valueOf(u.get("account_status")))) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"This account is suspended.");
        db.update("DELETE FROM auth_login_attempts WHERE email=? AND ip_address=?",email,ip);
        return Map.of("token",security.issueToken(String.valueOf(u.get("id")),foundRole),"user",publicUser(u));
    }
    @PostMapping("/auth/logout") public Map<String,Object> logout() { return Map.of("ok",true); }
    @GetMapping("/auth/me") public Map<String,Object> me(HttpServletRequest req) { Map<String,Object> u=user(uid(req)); active(u); return Map.of("user",publicUser(u)); }

    @GetMapping("/categories") public Map<String,Object> categories() { return Map.of("items",db.queryForList("SELECT id,name,sort_order AS sortOrder FROM categories ORDER BY sort_order")); }
    @GetMapping("/categories/{categoryId}/subcategories") public Map<String,Object> subcategories(@PathVariable long categoryId) {
        return Map.of("items",db.queryForList("SELECT id,category_id AS categoryId,name,sort_order AS sortOrder,is_other AS isOther FROM subcategories WHERE category_id=? ORDER BY sort_order",categoryId));
    }
    @GetMapping("/categories/subcategories/{subcategoryId}/secret-detail-templates") public Map<String,Object> templates(@PathVariable long subcategoryId,HttpServletRequest req) {
        Map<String,Object> account=user(uid(req)); requireMember(account); return Map.of("items",db.queryForList("SELECT template_id AS templateId,field_name AS fieldName,prompt,input_type AS inputType FROM secret_detail_templates WHERE subcategory_id=? AND active=1 ORDER BY template_id",subcategoryId));
    }

    @PostMapping("/posts") @Transactional
    public Map<String,Object> createPost(@RequestPart("data") Map<String,Object> data,@RequestPart(value="photos",required=false) List<MultipartFile> photoFiles,HttpServletRequest req) throws IOException {
        String userId=uid(req); Map<String,Object> account=user(userId); requireMember(account);
        String type=s(data,"postType"); if(!List.of("LOST","FOUND").contains(type)) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Post type must be LOST or FOUND.");
        long cat=n(data,"categoryId"), sub=n(data,"subcategoryId"); Map<String,Object> subRow;
        try { subRow=db.queryForMap("SELECT id,category_id,is_other FROM subcategories WHERE id=?",sub); } catch(Exception e) { throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Choose a valid subcategory."); }
        if(((Number)subRow.get("category_id")).longValue()!=cat) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"The subcategory does not belong to the selected category.");
        String other=s(data,"otherItemName");
        if(other==null||other.isBlank()) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Item name is required.");
        other=other.strip();
        if(other.length()>100) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Item name must be 100 characters or fewer.");
        String description=Objects.toString(data.get("shortDescription"),"").strip(); if(description.isBlank()||description.length()>60) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Short description must be 1–60 characters.");
        String event=eventTime(s(data,"eventAt")); Double lat=coordinate(data.get("latitude"),90,"Latitude"), lon=coordinate(data.get("longitude"),180,"Longitude");
        List<MultipartFile> files=photoFiles==null?List.of():photoFiles.stream().filter(f->!f.isEmpty()).toList();
        if(files.size()>8||("FOUND".equals(type)&&files.size()<3)) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Found reports require 3–8 photos. Lost reports may include up to 8 photos.");
        List<Map<String,Object>> secrets=new ArrayList<>(); Object raw=data.get("secretDetails"); if(raw instanceof List<?> list) for(Object item:list) if(item instanceof Map<?,?> m) { @SuppressWarnings("unchecked") Map<String,Object> x=(Map<String,Object>)m; secrets.add(x); }
        String contactType=s(data,"contactType"), contact=s(data,"contactValue");
        if("FOUND".equals(type)) { int min=3; if(secrets.size()<min) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Select at least 3 private secret details."); if(contactType==null||!List.of("PHONE","EMAIL").contains(contactType)||contact==null||contact.isBlank()) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"A private contact method and value are required."); }
        String id=security.newId();
        db.update("INSERT INTO posts(id,user_id,post_type,category_id,subcategory_id,other_item_name,short_description,event_at,latitude,longitude,contact_type,contact_value_encrypted) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",id,userId,type,cat,sub,other,description,event,lat,lon,"FOUND".equals(type)?contactType:null,"FOUND".equals(type)?security.encrypt(contact):null);
        List<String> savedPhotoKeys = new ArrayList<>();
        org.springframework.transaction.support.TransactionSynchronizationManager.registerSynchronization(
            new org.springframework.transaction.support.TransactionSynchronization() {
                @Override
                public void afterCompletion(int status) {
                    if (status != STATUS_COMMITTED) {
                        for (String key : savedPhotoKeys) {
                            try { images.delete(key); } catch (IOException ignored) { }
                        }
                    }
                }
            }
        );

        int order = 0;
        for (MultipartFile file : files) {
            String originalKey;
            try {
                originalKey = images.save(file);
                savedPhotoKeys.add(originalKey);
            } catch (IllegalArgumentException ex) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, ex.getMessage());
            }

            byte[] foregroundBytes = isnet.createForeground(file.getBytes());
            String foregroundKey;
            try {
                foregroundKey = images.saveForegroundPng(foregroundBytes);
                savedPhotoKeys.add(foregroundKey);
            } catch (IllegalArgumentException ex) {
                throw new ResponseStatusException(HttpStatus.BAD_REQUEST, ex.getMessage());
            }

            db.update("INSERT INTO post_photos(id,post_id,storage_key,content_type,byte_size,sort_order) VALUES(?,?,?,?,?,?)",
                security.newId(), id, originalKey, file.getContentType(), file.getSize(), order);

            db.update("INSERT INTO post_photos(id,post_id,storage_key,content_type,byte_size,sort_order) VALUES(?,?,?,?,?,?)",
                security.newId(), id, foregroundKey, "image/png", foregroundBytes.length, -(order + 1));

            order++;
        }
        if("FOUND".equals(type)) for(Map<String,Object> detail:secrets) { String template=Objects.toString(detail.get("templateId"),""), answer=Objects.toString(detail.get("answer"),"").strip();
            if(answer.isBlank()||db.queryForObject("SELECT COUNT(*) FROM secret_detail_templates WHERE template_id=? AND subcategory_id=? AND active=1",Integer.class,template,sub)==0) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Choose valid private prompts and answer each one.");
            db.update("INSERT INTO post_secret_details(id,post_id,template_id,answer_digest,answer_encrypted) VALUES(?,?,?,?,?)",security.newId(),id,template,security.secretDigest(answer),security.encrypt(answer)); }
        return Map.of("post",Map.of("id",id,"postType",type,"status","ACTIVE"));
    }

    @GetMapping("/posts/mine") public Map<String,Object> myPosts(HttpServletRequest req) {
        String userId=uid(req); requireMember(user(userId)); List<Map<String,Object>> rows=db.queryForList("SELECT p.id,p.post_type,p.category_id,c.name AS category,p.subcategory_id,s.name AS subcategory,p.short_description AS description,DATE_FORMAT(p.event_at,'%Y-%m-%d') AS date,p.post_status,p.matching_status,(SELECT COUNT(*) FROM post_photos ph WHERE ph.post_id=p.id AND ph.sort_order>=0) AS photo_count FROM posts p JOIN categories c ON c.id=p.category_id JOIN subcategories s ON s.id=p.subcategory_id WHERE p.user_id=? ORDER BY p.created_at DESC",userId);
        return Map.of("items",rows.stream().map(this::postSummary).toList());
    }
    private Map<String,Object> postSummary(Map<String,Object> r) { Map<String,Object>x=new LinkedHashMap<>(); x.put("id",r.get("id"));x.put("postType",r.get("post_type"));x.put("category",r.get("category"));x.put("subcategory",r.get("subcategory"));x.put("description",r.get("description"));x.put("date",r.get("date"));x.put("status",r.get("post_status"));x.put("matchingStatus",r.get("matching_status"));x.put("photoCount",r.get("photo_count"));return x; }

    @GetMapping("/posts/{postId}/suggestions") @Transactional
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

    private int appendPostImages(String postId, List<byte[]> target, int limit) throws IOException {
        List<Map<String,Object>> rows=db.queryForList(
                "SELECT storage_key FROM post_photos WHERE post_id=? AND sort_order>=0 ORDER BY sort_order LIMIT ?",
                postId,limit);
        for(Map<String,Object> row:rows) {
            target.add(Files.readAllBytes(images.resolve(String.valueOf(row.get("storage_key")))));
        }
        return rows.size();
    }
    private boolean categoryGate(Map<String,Object> lost,Map<String,Object> found) {
        long lc=((Number)lost.get("category_id")).longValue(),fc=((Number)found.get("category_id")).longValue(); boolean lo=lc==19,fo=fc==19,ls=truth(lost.get("is_other")),fs=truth(found.get("is_other"));
        if(lo&&fo)return true; if(lo)return fs; if(fo)return ls; return lc==fc&&((Number)lost.get("subcategory_id")).longValue()==((Number)found.get("subcategory_id")).longValue();
    }
    private Map<String,Object> mlRecord(Map<String,Object> r) { Map<String,Object>x=new LinkedHashMap<>();x.put("id",r.get("id"));x.put("description",r.getOrDefault("description",r.get("short_description")));x.put("otherItemName",r.get("other_item_name"));x.put("categoryId",r.get("category_id"));x.put("subcategoryId",r.get("subcategory_id"));x.put("category",r.get("category"));x.put("subcategory",r.get("subcategory"));x.put("isOther",truth(r.get("is_other")));x.put("eventAt",String.valueOf(r.get("event_at")));x.put("latitude",r.get("latitude"));x.put("longitude",r.get("longitude"));return x; }

    // Claim workflow. The claimant addresses a candidate by its rank, never by a Found Post ID.
    @PostMapping("/claims") @Transactional
    public Map<String,Object> startClaim(@RequestBody Map<String,Object> body,HttpServletRequest req) {
        String claimant=uid(req); requireMember(user(claimant));
        String lostId=Objects.toString(body.get("lostPostId"),""); int rank;
        try { rank=Integer.parseInt(Objects.toString(body.get("rank"),"")); } catch(Exception e) { throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Choose a valid match ranking."); }
        if(rank<1||rank>5) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Only the top five MIRA-Net candidates can be claimed.");
        Map<String,Object> candidate;
        try { candidate=db.queryForMap("SELECT mc.found_post_id,p.user_id AS finder_id FROM match_candidates mc JOIN posts l ON l.id=mc.lost_post_id JOIN posts p ON p.id=mc.found_post_id WHERE mc.lost_post_id=? AND mc.candidate_rank=? AND l.user_id=? AND l.post_type='LOST' AND l.post_status='ACTIVE' AND p.post_type='FOUND' AND p.post_status='ACTIVE'",lostId,rank,claimant); }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.NOT_FOUND,"This ranked candidate is no longer available. Run MIRA-Net again."); }
        String foundId=String.valueOf(candidate.get("found_post_id")), finder=String.valueOf(candidate.get("finder_id"));
        int total=db.queryForObject("SELECT COUNT(*) FROM post_secret_details WHERE post_id=?",Integer.class,foundId);
        if(total<3) throw new ResponseStatusException(HttpStatus.CONFLICT,"This Found Post does not have enough secret details for verification and cannot be claimed.");
        int required=requiredCorrect(total); String claimId=security.newId();
        boolean created=true;
        try {
            db.update("INSERT INTO claims(id,lost_post_id,found_post_id,claimant_user_id,finder_user_id,status,total_secret_details,required_correct) VALUES(?,?,?,?,?,'VERIFICATION_PENDING',?,?)",claimId,lostId,foundId,claimant,finder,total,required);
        } catch(org.springframework.dao.DuplicateKeyException e) {
            created=false;
            Map<String,Object> existing=db.queryForMap("SELECT id,status FROM claims WHERE lost_post_id=? AND found_post_id=? AND claimant_user_id=?",lostId,foundId,claimant);
            claimId=String.valueOf(existing.get("id"));
            if(!"VERIFICATION_PENDING".equals(String.valueOf(existing.get("status")))) throw new ResponseStatusException(HttpStatus.CONFLICT,"A claim already exists for this match. Check My Claims for its status.");
        }
        if(created) recordClaimStatus(claimId,"VERIFICATION_PENDING",claimant,"Claim started from MIRA-Net candidate rank "+rank+".");
        List<Map<String,Object>> prompts=db.queryForList("SELECT d.template_id AS templateId,t.field_name AS fieldName,t.prompt FROM post_secret_details d JOIN secret_detail_templates t ON t.template_id=d.template_id WHERE d.post_id=? ORDER BY d.created_at,d.template_id",foundId);
        audit(claimant,"CLAIM_STARTED","CLAIM",claimId,"{\"rank\":"+rank+"}");
        return Map.of("claimId",claimId,"status","VERIFICATION_PENDING","totalDetails",total,"requiredCorrect",required,"prompts",prompts);
    }

    private int requiredCorrect(int total) {
        if(total==3) return 3; if(total==4) return 3; if(total==5) return 4; if(total==6) return 5;
        return (int)Math.ceil(total*0.85d);
    }

    @PostMapping("/claims/{claimId}/verify") @Transactional
    public Map<String,Object> verifyClaim(@PathVariable String claimId,@RequestBody Map<String,Object> body,HttpServletRequest req) {
        String claimant=uid(req); requireMember(user(claimant));
        Map<String,Object> claim=claimForParty(claimId,claimant,"claimant_user_id");
        if(!"VERIFICATION_PENDING".equals(String.valueOf(claim.get("status")))) throw new ResponseStatusException(HttpStatus.CONFLICT,"Secret verification is not pending for this claim.");
        Object raw=body.get("answers"); if(!(raw instanceof List<?> submitted)) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Submit answers for the secret details.");
        List<Map<String,Object>> expected=db.queryForList("SELECT template_id,answer_digest FROM post_secret_details WHERE post_id=? ORDER BY created_at,template_id",claim.get("found_post_id"));
        Map<String,String> answers=new HashMap<>();
        for(Object item:submitted) if(item instanceof Map<?,?> m) { String id=Objects.toString(m.get("templateId"),""); String answer=Objects.toString(m.get("answer"),"").strip(); if(!id.isBlank()) answers.put(id,answer); }
        int correct=0; for(Map<String,Object> secret:expected) { String answer=answers.get(String.valueOf(secret.get("template_id"))); if(answer!=null&&!answer.isBlank()&&MessageDigest.isEqual(String.valueOf(secret.get("answer_digest")).getBytes(java.nio.charset.StandardCharsets.UTF_8),security.secretDigest(answer).getBytes(java.nio.charset.StandardCharsets.UTF_8))) correct++; }
        int required=((Number)claim.get("required_correct")).intValue(); boolean passed=correct>=required;
        db.update("UPDATE claims SET correct_answers=?,verification_attempts=verification_attempts+1,status=?,verified_at=CASE WHEN ? THEN CURRENT_TIMESTAMP ELSE verified_at END WHERE id=?",correct,passed?"QUESTIONS_PENDING":"VERIFICATION_FAILED",passed,claimId);
        recordClaimStatus(claimId,passed?"QUESTIONS_PENDING":"VERIFICATION_FAILED",claimant,"Secret Detail Verification: "+correct+" correct; "+required+" required.");
        audit(claimant,passed?"CLAIM_SECRET_VERIFIED":"CLAIM_SECRET_FAILED","CLAIM",claimId,"{\"correct\":"+correct+",\"required\":"+required+"}");
        return Map.of("claimId",claimId,"status",passed?"QUESTIONS_PENDING":"VERIFICATION_FAILED","correctAnswers",correct,"requiredCorrect",required,"totalDetails",expected.size(),"message",passed?"Secret verification passed. Wait for the Finder's follow-up questions.":"Secret verification did not meet the required threshold.");
    }

    @GetMapping("/claims/mine")
    public Map<String,Object> myClaims(HttpServletRequest req) {
        String claimant=uid(req); requireMember(user(claimant));
        List<Map<String,Object>> rows=db.queryForList("SELECT c.id,c.status,c.total_secret_details,c.required_correct,c.correct_answers,c.verification_attempts,c.created_at,c.verified_at,c.decided_at,c.decision_note,p.short_description AS found_description,DATE_FORMAT(p.event_at,'%Y-%m-%d') AS found_date,cat.name AS category FROM claims c JOIN posts p ON p.id=c.found_post_id JOIN categories cat ON cat.id=p.category_id WHERE c.claimant_user_id=? ORDER BY c.created_at DESC",claimant);
        List<Map<String,Object>> items=new ArrayList<>();
        for(Map<String,Object> row:rows) { Map<String,Object> x=new LinkedHashMap<>(); x.put("claimId",row.get("id"));x.put("status",row.get("status"));x.put("totalDetails",row.get("total_secret_details"));x.put("requiredCorrect",row.get("required_correct"));x.put("correctAnswers",row.get("correct_answers"));x.put("verificationAttempts",row.get("verification_attempts"));x.put("createdAt",row.get("created_at"));x.put("verifiedAt",row.get("verified_at"));x.put("decidedAt",row.get("decided_at"));x.put("decisionNote",row.get("decision_note"));x.put("foundDescription",row.get("found_description"));x.put("foundDate",row.get("found_date"));x.put("category",row.get("category"));
            List<Map<String,Object>> qs=db.queryForList("SELECT q.id,q.question_text AS questionText,q.sort_order AS sortOrder,a.answer_encrypted AS answerEncrypted FROM claim_questions q LEFT JOIN claim_question_answers a ON a.question_id=q.id WHERE q.claim_id=? ORDER BY q.sort_order",row.get("id")); List<Map<String,Object>> questionOut=new ArrayList<>(); for(Map<String,Object> q:qs){Map<String,Object> z=new LinkedHashMap<>();z.put("questionId",q.get("id"));z.put("question",q.get("questionText"));z.put("sortOrder",q.get("sortOrder"));String encrypted=(String)q.get("answerEncrypted");z.put("answer",encrypted==null?null:security.decrypt(encrypted));questionOut.add(z);} x.put("questions",questionOut);
            List<Map<String,Object>> history=db.queryForList("SELECT status, note, created_at AS createdAt FROM claim_status_history WHERE claim_id=? ORDER BY created_at,id",row.get("id")); x.put("history",history);
            if("APPROVED".equals(String.valueOf(row.get("status")))) { Map<String,Object> contact=db.queryForMap("SELECT contact_type,contact_value_encrypted FROM posts WHERE id=(SELECT found_post_id FROM claims WHERE id=?)",row.get("id")); x.put("finderContactType",contact.get("contact_type"));String enc=(String)contact.get("contact_value_encrypted");x.put("finderContact",enc==null?null:security.decrypt(enc)); }
            items.add(x);
        }
        return Map.of("items",items);
    }

    @GetMapping("/claims/received")
    public Map<String,Object> receivedClaims(HttpServletRequest req) {
        String finder=uid(req); requireMember(user(finder));
        List<Map<String,Object>> rows=db.queryForList("SELECT c.id,c.status,c.total_secret_details,c.required_correct,c.correct_answers,c.created_at,l.short_description AS lost_description,DATE_FORMAT(l.event_at,'%Y-%m-%d') AS lost_date,cat.name AS category,u.full_name AS claimant_name FROM claims c JOIN posts l ON l.id=c.lost_post_id JOIN categories cat ON cat.id=l.category_id JOIN users u ON u.id=c.claimant_user_id WHERE c.finder_user_id=? ORDER BY c.created_at DESC",finder);
        List<Map<String,Object>> items=new ArrayList<>(); for(Map<String,Object> r:rows){Map<String,Object>x=new LinkedHashMap<>();x.put("claimId",r.get("id"));x.put("status",r.get("status"));x.put("totalDetails",r.get("total_secret_details"));x.put("requiredCorrect",r.get("required_correct"));x.put("correctAnswers",r.get("correct_answers"));x.put("createdAt",r.get("created_at"));x.put("lostDescription",r.get("lost_description"));x.put("lostDate",r.get("lost_date"));x.put("category",r.get("category"));x.put("claimantName",r.get("claimant_name"));
            List<Map<String,Object>> qa=db.queryForList("SELECT q.id,q.question_text AS question_text,a.answer_encrypted AS answer_encrypted FROM claim_questions q LEFT JOIN claim_question_answers a ON a.question_id=q.id WHERE q.claim_id=? ORDER BY q.sort_order",r.get("id")); List<Map<String,Object>> qout=new ArrayList<>(); for(Map<String,Object> q:qa){Map<String,Object> z=new LinkedHashMap<>();z.put("question",q.get("question_text"));String enc=(String)q.get("answer_encrypted");z.put("answer",enc==null?null:security.decrypt(enc));qout.add(z);} x.put("questions",qout); items.add(x);} return Map.of("items",items);
    }

    @PostMapping("/claims/{claimId}/questions") @Transactional
    public Map<String,Object> askClaimQuestions(@PathVariable String claimId,@RequestBody Map<String,Object> body,HttpServletRequest req) {
        String finder=uid(req); requireMember(user(finder)); Map<String,Object> claim=claimForParty(claimId,finder,"finder_user_id");
        if(!"QUESTIONS_PENDING".equals(String.valueOf(claim.get("status")))) throw new ResponseStatusException(HttpStatus.CONFLICT,"This claim is not waiting for Finder questions.");
        Object raw=body.get("questions"); if(!(raw instanceof List<?> questions)||questions.size()<1||questions.size()>3) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Ask between 1 and 3 follow-up questions.");
        db.update("DELETE FROM claim_questions WHERE claim_id=?",claimId); int order=0; for(Object q:questions){String question=Objects.toString(q,"").strip();if(question.isBlank()||question.length()>500)throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Each question must contain 1–500 characters.");db.update("INSERT INTO claim_questions(id,claim_id,question_text,sort_order) VALUES(?,?,?,?)",security.newId(),claimId,question,order++);}
        db.update("UPDATE claims SET status='CLAIMANT_ANSWERS_PENDING' WHERE id=?",claimId); recordClaimStatus(claimId,"CLAIMANT_ANSWERS_PENDING",finder,"Finder sent "+order+" follow-up question(s)."); audit(finder,"CLAIM_QUESTIONS_SENT","CLAIM",claimId,null); return Map.of("claimId",claimId,"status","CLAIMANT_ANSWERS_PENDING","questionCount",order);
    }

    @PostMapping("/claims/{claimId}/answers") @Transactional
    public Map<String,Object> answerClaimQuestions(@PathVariable String claimId,@RequestBody Map<String,Object> body,HttpServletRequest req) {
        String claimant=uid(req); requireMember(user(claimant)); Map<String,Object> claim=claimForParty(claimId,claimant,"claimant_user_id");
        if(!"CLAIMANT_ANSWERS_PENDING".equals(String.valueOf(claim.get("status")))) throw new ResponseStatusException(HttpStatus.CONFLICT,"This claim is not waiting for your answers.");
        Object raw=body.get("answers"); if(!(raw instanceof List<?> answers)) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Submit an answer to each follow-up question.");
        List<Map<String,Object>> questions=db.queryForList("SELECT id FROM claim_questions WHERE claim_id=? ORDER BY sort_order",claimId); if(answers.size()!=questions.size()) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Answer every follow-up question.");
        Map<String,String> supplied=new HashMap<>(); for(Object item:answers)if(item instanceof Map<?,?> m)supplied.put(Objects.toString(m.get("questionId"),""),Objects.toString(m.get("answer"),"").strip());
        for(Map<String,Object> q:questions){String id=String.valueOf(q.get("id")),answer=supplied.get(id);if(answer==null||answer.isBlank()||answer.length()>2000)throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Every answer must contain 1–2000 characters.");db.update("INSERT INTO claim_question_answers(id,question_id,claimant_user_id,answer_encrypted) VALUES(?,?,?,?)",security.newId(),id,claimant,security.encrypt(answer));}
        db.update("UPDATE claims SET status='REVIEW_PENDING' WHERE id=?",claimId); recordClaimStatus(claimId,"REVIEW_PENDING",claimant,"Claimant submitted all Finder answers."); audit(claimant,"CLAIM_ANSWERS_SUBMITTED","CLAIM",claimId,null); return Map.of("claimId",claimId,"status","REVIEW_PENDING");
    }

    @PostMapping("/claims/{claimId}/decision") @Transactional
    public Map<String,Object> decideClaim(@PathVariable String claimId,@RequestBody Map<String,Object> body,HttpServletRequest req) {
        String finder=uid(req); requireMember(user(finder)); Map<String,Object> claim=claimForParty(claimId,finder,"finder_user_id");
        if(!"REVIEW_PENDING".equals(String.valueOf(claim.get("status")))) throw new ResponseStatusException(HttpStatus.CONFLICT,"This claim is not ready for Finder review.");
        String decision=Objects.toString(body.get("decision"),"").toUpperCase(Locale.ROOT); if(!List.of("APPROVED","REJECTED").contains(decision)) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Choose APPROVED or REJECTED.");
        String note=Objects.toString(body.get("note"),"").strip(); if(note.length()>500)throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Decision note is too long.");
        if("APPROVED".equals(decision)) {
            Map<String,Object> found=db.queryForMap("SELECT post_status FROM posts WHERE id=? FOR UPDATE",claim.get("found_post_id"));
            if(!"ACTIVE".equals(String.valueOf(found.get("post_status")))) throw new ResponseStatusException(HttpStatus.CONFLICT,"This Found Post is no longer available for approval.");
        }
        db.update("UPDATE claims SET status=?,decision_note=?,decided_at=CURRENT_TIMESTAMP WHERE id=?",decision,note.isBlank()?null:note,claimId);
        recordClaimStatus(claimId,decision,finder,note.isBlank()?null:note);
        if("APPROVED".equals(decision)) {
            db.update("UPDATE posts SET post_status='MATCHED' WHERE id=? AND post_status='ACTIVE'",claim.get("found_post_id"));
            List<Map<String,Object>> otherClaims=db.queryForList("SELECT id FROM claims WHERE found_post_id=? AND id<>? AND status NOT IN ('APPROVED','REJECTED','VERIFICATION_FAILED') FOR UPDATE",claim.get("found_post_id"),claimId);
            for(Map<String,Object> other:otherClaims){String otherId=String.valueOf(other.get("id"));db.update("UPDATE claims SET status='REJECTED',decision_note='Another claim was approved for this Found Post.',decided_at=CURRENT_TIMESTAMP WHERE id=?",otherId);recordClaimStatus(otherId,"REJECTED",finder,"Another claim was approved for this Found Post.");}
        }
        audit(finder,"CLAIM_"+decision,"CLAIM",claimId,null); return Map.of("claimId",claimId,"status",decision,"contactReleased", "APPROVED".equals(decision));
    }

    private void recordClaimStatus(String claimId,String status,String actor,String note) {
        db.update("INSERT INTO claim_status_history(id,claim_id,status,actor_user_id,note) VALUES(?,?,?,?,?)",security.newId(),claimId,status,actor,note);
    }

    private Map<String,Object> claimForParty(String claimId,String userId,String partyColumn) {
        if(!List.of("claimant_user_id","finder_user_id").contains(partyColumn)) throw new IllegalArgumentException("Invalid claim access role.");
        try { return db.queryForMap("SELECT * FROM claims WHERE id=? AND "+partyColumn+"=? FOR UPDATE",claimId,userId); }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Claim not found or access denied."); }
    }

    @GetMapping("/posts/{postId}")
    public Map<String,Object> ownPostDetails(@PathVariable String postId,HttpServletRequest req) {
        String accountId=uid(req); Map<String,Object> account=user(accountId); active(account);
        if("USER".equals(role(account))) requireMember(account); else if(!admin(account)) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"Only the post owner or Admin may view full post details.");
        Map<String,Object> post;
        try { post=db.queryForMap("SELECT p.id,p.user_id,p.post_type,p.other_item_name,p.short_description,p.event_at,p.post_status,p.matching_status,p.contact_type,p.contact_value_encrypted,p.latitude,p.longitude,c.name AS category,s.name AS subcategory FROM posts p JOIN categories c ON c.id=p.category_id JOIN subcategories s ON s.id=p.subcategory_id WHERE p.id=?",postId); }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Post not found."); }
        if(!accountId.equals(String.valueOf(post.get("user_id")))&&!admin(account)) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"This post is private.");
        return Map.of("post",privatePostDetails(post));
    }

    @GetMapping("/admin/posts/{postId}")
    public Map<String,Object> adminPostDetails(@PathVariable String postId,HttpServletRequest req) {
        Map<String,Object> account=user(uid(req)); requireAdmin(account);
        Map<String,Object> post;
        try { post=db.queryForMap("SELECT p.id,p.user_id,p.post_type,p.other_item_name,p.short_description,p.event_at,p.post_status,p.matching_status,p.contact_type,p.contact_value_encrypted,p.latitude,p.longitude,c.name AS category,s.name AS subcategory FROM posts p JOIN categories c ON c.id=p.category_id JOIN subcategories s ON s.id=p.subcategory_id WHERE p.id=?",postId); }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Post not found."); }
        return Map.of("post",privatePostDetails(post));
    }

    private Map<String,Object> privatePostDetails(Map<String,Object> row) {
        Map<String,Object> out=new LinkedHashMap<>();
        out.put("id",row.get("id")); out.put("postType",row.get("post_type")); out.put("category",row.get("category")); out.put("subcategory",row.get("subcategory"));
        out.put("otherItemName",row.get("other_item_name")); out.put("description",row.get("short_description")); out.put("eventAt",String.valueOf(row.get("event_at")));
        out.put("status",row.get("post_status")); out.put("matchingStatus",row.get("matching_status"));
        out.put("locationSelected",row.get("latitude")!=null&&row.get("longitude")!=null);
        out.put("contactType",row.get("contact_type"));
        String encryptedContact=(String)row.get("contact_value_encrypted"); out.put("contactValue",encryptedContact==null?null:security.decrypt(encryptedContact));
        List<Map<String,Object>> secrets=db.queryForList("SELECT t.field_name AS field_name,t.prompt AS prompt,d.answer_encrypted AS answer_encrypted FROM post_secret_details d JOIN secret_detail_templates t ON t.template_id=d.template_id WHERE d.post_id=? ORDER BY d.created_at,d.template_id",row.get("id"));
        List<Map<String,Object>> secretOut=new ArrayList<>();
        for(Map<String,Object> secret:secrets) { Map<String,Object> item=new LinkedHashMap<>(); item.put("fieldName",secret.get("field_name")); item.put("prompt",secret.get("prompt")); String value=(String)secret.get("answer_encrypted"); item.put("answer",value==null?null:security.decrypt(value)); item.put("legacyUnavailable",value==null); secretOut.add(item); }
        out.put("secretDetails",secretOut);
        out.put("photos",db.queryForList("SELECT id,sort_order AS sortOrder,content_type AS contentType,byte_size AS byteSize FROM post_photos WHERE post_id=? AND sort_order>=0 ORDER BY sort_order",row.get("id")));
        return out;
    }

    @GetMapping("/photos/{photoId}")
    public ResponseEntity<Resource> photo(@PathVariable String photoId,HttpServletRequest req) {
        String id=uid(req); Map<String,Object> account=user(id); active(account); if(!admin(account)) requireMember(account); Map<String,Object> row;
        try { row=db.queryForMap("SELECT ph.storage_key,ph.content_type,p.user_id FROM post_photos ph JOIN posts p ON p.id=ph.post_id WHERE ph.id=?",photoId); } catch(Exception e) { throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Photo not found."); }
        if(!id.equals(String.valueOf(row.get("user_id")))&&!admin(account)) throw new ResponseStatusException(HttpStatus.FORBIDDEN,"This photo is private.");
        try { return ResponseEntity.ok().contentType(MediaType.parseMediaType(String.valueOf(row.get("content_type")))).header(HttpHeaders.CACHE_CONTROL,"private, no-store").body(new FileSystemResource(images.resolve(String.valueOf(row.get("storage_key"))))); }
        catch(Exception e) { throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Photo not found."); }
    }

    @GetMapping("/staff/summary") public Map<String,Object> staffSummary(HttpServletRequest req) {
        Map<String,Object> u=user(uid(req)); requireStaff(u);
        if(!admin(u)) return Map.of("moderatorAccess",true);
        return Map.of("users",db.queryForObject("SELECT COUNT(*) FROM users WHERE account_role='USER'",Integer.class),"activePosts",db.queryForObject("SELECT COUNT(*) FROM posts WHERE post_status='ACTIVE'",Integer.class),"lostPosts",db.queryForObject("SELECT COUNT(*) FROM posts WHERE post_type='LOST'",Integer.class),"foundPosts",db.queryForObject("SELECT COUNT(*) FROM posts WHERE post_type='FOUND'",Integer.class),"suspendedUsers",db.queryForObject("SELECT COUNT(*) FROM users WHERE account_status='SUSPENDED'",Integer.class));
    }
    @GetMapping("/staff/posts") public Map<String,Object> staffPosts(HttpServletRequest req) {
        Map<String,Object> u=user(uid(req)); requireStaff(u);
        if(!admin(u)) {
            List<Map<String,Object>> rows=db.queryForList("SELECT p.id,c.name AS category,p.short_description AS description,DATE_FORMAT(p.event_at,'%Y-%m-%d') AS date FROM posts p JOIN categories c ON c.id=p.category_id WHERE p.post_status IN ('ACTIVE','MATCHED','CLOSED') ORDER BY p.created_at DESC LIMIT 300");
            List<Map<String,Object>> out=new ArrayList<>(); for(Map<String,Object> r:rows) { Map<String,Object>x=new LinkedHashMap<>();x.put("id",r.get("id"));x.put("category",r.get("category"));x.put("description",r.get("description"));x.put("date",r.get("date"));out.add(x); } return Map.of("items",out);
        }
        List<Map<String,Object>> rows=db.queryForList("SELECT p.id,p.post_type,c.name AS category,s.name AS subcategory,p.short_description AS description,DATE_FORMAT(p.event_at,'%Y-%m-%d') AS date,p.post_status AS status,u.full_name AS owner_name FROM posts p JOIN categories c ON c.id=p.category_id JOIN subcategories s ON s.id=p.subcategory_id JOIN users u ON u.id=p.user_id ORDER BY p.created_at DESC LIMIT 300");
        List<Map<String,Object>> out=new ArrayList<>(); for(Map<String,Object> r:rows) { Map<String,Object>x=new LinkedHashMap<>();x.put("id",r.get("id"));x.put("postType",r.get("post_type"));x.put("category",r.get("category"));x.put("subcategory",r.get("subcategory"));x.put("description",r.get("description"));x.put("date",r.get("date"));x.put("status",r.get("status"));x.put("ownerName",r.get("owner_name"));out.add(x); } return Map.of("items",out);
    }
    @PostMapping("/staff/posts/{postId}/status") @Transactional public Map<String,Object> postStatus(@PathVariable String postId,@RequestBody Map<String,Object> body,HttpServletRequest req) {
        String actor=uid(req); Map<String,Object> u=user(actor); requireStaff(u); String status=Objects.toString(body.get("status"),"");
        if(!List.of("ACTIVE","REMOVED","CLOSED").contains(status)) throw new ResponseStatusException(HttpStatus.BAD_REQUEST,"Invalid post status.");
        if("ACTIVE".equals(status)) requireAdmin(u); // Only Admin can restore a removed report.
        int count=db.update("UPDATE posts SET post_status=? WHERE id=?",status,postId); if(count!=1) throw new ResponseStatusException(HttpStatus.NOT_FOUND,"Post not found.");
        audit(actor,"POST_STATUS_CHANGED","POST",postId,"{\"status\":\""+status+"\"}"); return Map.of("ok",true,"status",status);
    }
    @GetMapping("/admin/audit") public Map<String,Object> auditEvents(HttpServletRequest req) {
        Map<String,Object> u=user(uid(req)); requireAdmin(u);
        return Map.of("items",db.queryForList("SELECT a.id,a.event_type AS eventType,a.entity_type AS entityType,a.entity_id AS entityId,a.event_metadata AS metadata,a.created_at AS createdAt,u.full_name AS actorName FROM audit_events a LEFT JOIN users u ON u.id=a.actor_user_id ORDER BY a.created_at DESC LIMIT 250"));
    }
}
