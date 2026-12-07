package com.lostlink.service;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.client.RestClient;
import org.springframework.web.server.ResponseStatusException;
import java.util.List;
import java.util.Map;

@Service
public class MiraClientService {
    private final RestClient client;
    private final String url, token;
    public MiraClientService(RestClient client, @Value("${lostlink.ml-url}") String url, @Value("${lostlink.ml-token}") String token) {
        this.client=client; this.url=url; this.token=token;
    }
    @SuppressWarnings("unchecked")
    public List<Map<String,Object>> rank(Map<String,Object> payload) {
        try {
            Map<String,Object> response=client.post().uri(url+"/api/v1/predict")
                .header("X-ML-Token",token).body(payload).retrieve().body(Map.class);
            if(response==null || !(response.get("items") instanceof List<?>)) throw new IllegalStateException("Invalid MIRA-Net response");
            return (List<Map<String,Object>>)response.get("items");
        } catch (Exception e) {
            throw new ResponseStatusException(HttpStatus.SERVICE_UNAVAILABLE,
                "MIRA-Net is not ready. Start the Python model service and make sure multilingual-E5 has been installed and downloaded.");
        }
    }
    public boolean isHealthy() {
        try { Map<?,?> h=client.get().uri(url+"/health").retrieve().body(Map.class); return h!=null && Boolean.TRUE.equals(h.get("ranking_ready")); }
        catch(Exception e){return false;}
    }
}
