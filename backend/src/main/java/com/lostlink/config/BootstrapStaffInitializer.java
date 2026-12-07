package com.lostlink.config;

import com.lostlink.service.SecurityService;
import org.springframework.boot.CommandLineRunner;
import org.springframework.core.env.Environment;
import org.springframework.jdbc.core.JdbcTemplate;
import org.springframework.stereotype.Component;

import java.util.Locale;
import java.util.UUID;

@Component
public class BootstrapStaffInitializer implements CommandLineRunner {
    private final JdbcTemplate db;
    private final SecurityService security;
    private final Environment env;
    public BootstrapStaffInitializer(JdbcTemplate db, SecurityService security, Environment env) { this.db=db; this.security=security; this.env=env; }
    @Override public void run(String... args) {
        bootstrap("ADMIN", "LOSTLINK_BOOTSTRAP_ADMIN_EMAIL", "LOSTLINK_BOOTSTRAP_ADMIN_PASSWORD", "LOSTLINK_BOOTSTRAP_ADMIN_NAME");
        bootstrap("MODERATOR", "LOSTLINK_BOOTSTRAP_MODERATOR_EMAIL", "LOSTLINK_BOOTSTRAP_MODERATOR_PASSWORD", "LOSTLINK_BOOTSTRAP_MODERATOR_NAME");
    }
    private void bootstrap(String role,String emailKey,String passwordKey,String nameKey) {
        String email=env.getProperty(emailKey,"").strip().toLowerCase(Locale.ROOT), password=env.getProperty(passwordKey,"");
        if(email.isBlank()||password.isEmpty()) return;
        if(password.length()>128) { System.err.println("LostLink: "+role+" bootstrap skipped; password must be 1-128 characters."); return; }
        String name=env.getProperty(nameKey,role.equals("ADMIN")?"LostLink Administrator":"LostLink Moderator");
        String passwordHash=security.hashPassword(password);
        int updated=db.update("UPDATE users SET full_name=?,password_hash=?,account_role=?,account_status='ACTIVE',suspended_at=NULL,updated_at=CURRENT_TIMESTAMP WHERE email=?",name,passwordHash,role,email);
        if(updated==0) db.update("INSERT INTO users(id,full_name,email,password_hash,account_role) VALUES(?,?,?,?,?)",UUID.randomUUID().toString(),name,email,passwordHash,role);
        System.out.println("LostLink: configured the "+role+" account for "+email+" from environment configuration.");
    }
}
