package com.lostlink.service;

import com.fasterxml.jackson.databind.ObjectMapper;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpStatus;
import org.springframework.stereotype.Service;
import org.springframework.web.server.ResponseStatusException;

import javax.crypto.Cipher;
import javax.crypto.Mac;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.GCMParameterSpec;
import javax.crypto.spec.PBEKeySpec;
import javax.crypto.spec.SecretKeySpec;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.SecureRandom;
import java.time.Instant;
import java.util.Base64;
import java.util.HashMap;
import java.util.Map;
import java.util.UUID;

@Service
public class SecurityService {
    private final ObjectMapper mapper = new ObjectMapper();
    private final SecureRandom random = new SecureRandom();
    private final byte[] jwtKey;
    private final byte[] encryptionKey;

    public SecurityService(@Value("${lostlink.jwt-secret}") String jwtSecret,
                           @Value("${lostlink.encryption-secret}") String encryptionSecret) {
        this.jwtKey = sha256(jwtSecret.getBytes(StandardCharsets.UTF_8));
        this.encryptionKey = sha256(encryptionSecret.getBytes(StandardCharsets.UTF_8));
    }

    public String hashPassword(String password) {
        try {
            byte[] salt = new byte[16]; random.nextBytes(salt);
            PBEKeySpec spec = new PBEKeySpec(password.toCharArray(), salt, 210000, 256);
            byte[] hash = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256").generateSecret(spec).getEncoded();
            spec.clearPassword();
            return "pbkdf2$210000$" + b64(salt) + "$" + b64(hash);
        } catch (Exception e) { throw new IllegalStateException("Password hashing is unavailable", e); }
    }

    public boolean verifyPassword(String password, String stored) {
        try {
            String[] parts = stored.split("\\$");
            if (parts.length != 4 || !parts[0].equals("pbkdf2")) return false;
            int iterations = Integer.parseInt(parts[1]);
            byte[] salt = Base64.getDecoder().decode(parts[2]);
            byte[] expected = Base64.getDecoder().decode(parts[3]);
            PBEKeySpec spec = new PBEKeySpec(password.toCharArray(), salt, iterations, expected.length * 8);
            byte[] actual = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256").generateSecret(spec).getEncoded();
            spec.clearPassword();
            return MessageDigest.isEqual(expected, actual);
        } catch (Exception e) { return false; }
    }

    public String issueToken(String userId, String role) {
        try {
            Map<String,Object> header = Map.of("alg", "HS256", "typ", "JWT");
            Map<String,Object> payload = new HashMap<>();
            payload.put("sub", userId); payload.put("role", role); payload.put("exp", Instant.now().plusSeconds(60L * 60 * 24 * 7).getEpochSecond());
            String unsigned = b64url(mapper.writeValueAsBytes(header)) + "." + b64url(mapper.writeValueAsBytes(payload));
            return unsigned + "." + b64url(hmac(jwtKey, unsigned.getBytes(StandardCharsets.UTF_8)));
        } catch (Exception e) { throw new IllegalStateException("Token generation failed", e); }
    }

    @SuppressWarnings("unchecked")
    public Map<String,Object> tokenClaims(String token) {
        try {
            String[] parts = token.split("\\.");
            if (parts.length != 3) throw new IllegalArgumentException();
            String unsigned = parts[0] + "." + parts[1];
            byte[] expected = hmac(jwtKey, unsigned.getBytes(StandardCharsets.UTF_8));
            if (!MessageDigest.isEqual(expected, Base64.getUrlDecoder().decode(parts[2]))) throw new IllegalArgumentException();
            Map<String,Object> claims = mapper.readValue(Base64.getUrlDecoder().decode(parts[1]), Map.class);
            if (Long.parseLong(String.valueOf(claims.get("exp"))) < Instant.now().getEpochSecond()) throw new IllegalArgumentException();
            return claims;
        } catch (Exception e) { throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Your session has expired. Please sign in again."); }
    }

    public String requireUserId(String authorization) {
        if (authorization == null || !authorization.startsWith("Bearer ")) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Please sign in to continue.");
        Object sub = tokenClaims(authorization.substring(7)).get("sub");
        if (sub == null) throw new ResponseStatusException(HttpStatus.UNAUTHORIZED, "Invalid session.");
        return String.valueOf(sub);
    }

    public String encrypt(String plain) {
        if (plain == null) return null;
        try {
            byte[] iv = new byte[12]; random.nextBytes(iv);
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.ENCRYPT_MODE, new SecretKeySpec(encryptionKey, "AES"), new GCMParameterSpec(128, iv));
            byte[] ciphertext = cipher.doFinal(plain.getBytes(StandardCharsets.UTF_8));
            return b64(iv) + "." + b64(ciphertext);
        } catch (Exception e) { throw new IllegalStateException("Private-field encryption failed", e); }
    }

    public String decrypt(String value) {
        if (value == null || value.isBlank()) return null;
        try {
            String[] p = value.split("\\.");
            Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");
            cipher.init(Cipher.DECRYPT_MODE, new SecretKeySpec(encryptionKey, "AES"), new GCMParameterSpec(128, Base64.getDecoder().decode(p[0])));
            return new String(cipher.doFinal(Base64.getDecoder().decode(p[1])), StandardCharsets.UTF_8);
        } catch (Exception e) { throw new IllegalStateException("Could not decrypt a private value", e); }
    }

    public String secretDigest(String value) {
        String normalized = value == null ? "" : value.strip().toLowerCase().replaceAll("\\s+", " ");
        return hex(hmac(encryptionKey, normalized.getBytes(StandardCharsets.UTF_8)));
    }

    private static byte[] sha256(byte[] value) {
        try { return MessageDigest.getInstance("SHA-256").digest(value); }
        catch (Exception e) { throw new IllegalStateException(e); }
    }
    private static byte[] hmac(byte[] key, byte[] value) {
        try { Mac mac = Mac.getInstance("HmacSHA256"); mac.init(new SecretKeySpec(key, "HmacSHA256")); return mac.doFinal(value); }
        catch (Exception e) { throw new IllegalStateException(e); }
    }
    private static String b64(byte[] v) { return Base64.getEncoder().encodeToString(v); }
    private static String b64url(byte[] v) { return Base64.getUrlEncoder().withoutPadding().encodeToString(v); }
    private static String hex(byte[] v) { StringBuilder s=new StringBuilder(); for(byte b:v)s.append(String.format("%02x",b)); return s.toString(); }
    public String newId() { return UUID.randomUUID().toString(); }
}
